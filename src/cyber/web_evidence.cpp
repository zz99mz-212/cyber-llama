// -----------------------------------------------------------------------------
// Deterministic offline web-evidence adapter/front-end (cyber-llama, R136).
// Clean-room C++17, no external libraries, no network, no threads, no wall
// clock reads, classical CPU only. See include/cyber_llama/web_evidence.hpp.
// -----------------------------------------------------------------------------

#include "cyber_llama/web_evidence.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace web_evidence {

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained, deterministic
// -----------------------------------------------------------------------------

struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    size_t   buflen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32 - n));
    }

    void init() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0;
        buflen = 0;
    }

    void transform(const uint8_t * block) {
        static const uint32_t k[64] = {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * data, size_t len) {
        bitlen += static_cast<uint64_t>(len) * 8u;
        while (len > 0) {
            size_t take = 64 - buflen;
            if (take > len) take = len;
            std::memcpy(buf + buflen, data, take);
            buflen += take;
            data += take;
            len -= take;
            if (buflen == 64) {
                transform(buf);
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        uint64_t bits = bitlen;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buflen != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xffu);
        }
        update(len_be, 8);
        static const char * hex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            uint32_t v = state[i];
            for (int j = 3; j >= 0; --j) {
                uint8_t b = static_cast<uint8_t>((v >> (j * 8)) & 0xffu);
                out.push_back(hex[b >> 4]);
                out.push_back(hex[b & 0x0f]);
            }
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// Small ASCII/UTF-8 helpers
// -----------------------------------------------------------------------------

char lower_ascii(char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<char>(c - 'A' + 'a');
    return c;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(lower_ascii(c));
    return out;
}

bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool is_ascii_alnum(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }

bool is_ascii_alpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string_view trim_view(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && is_ascii_space(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && is_ascii_space(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string trim_string(std::string_view s) {
    std::string_view v = trim_view(s);
    return std::string(v.data(), v.size());
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    if (std::numeric_limits<uint64_t>::max() - a < b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

bool is_cont_byte(unsigned char c) { return (c & 0xC0u) == 0x80u; }

size_t decode_utf8(std::string_view s, size_t i, uint32_t & cp) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80u) {
        cp = c;
        return 1;
    }
    int need = 0;
    uint32_t val = 0;
    if ((c & 0xE0u) == 0xC0u) { need = 1; val = c & 0x1Fu; }
    else if ((c & 0xF0u) == 0xE0u) { need = 2; val = c & 0x0Fu; }
    else if ((c & 0xF8u) == 0xF0u) { need = 3; val = c & 0x07u; }
    else { cp = 0xFFFDu; return 1; }
    if (i + static_cast<size_t>(need) >= s.size()) { cp = 0xFFFDu; return 1; }
    for (int k = 1; k <= need; ++k) {
        unsigned char cc = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
        if ((cc & 0xC0u) != 0x80u) { cp = 0xFFFDu; return 1; }
        val = (val << 6) | (cc & 0x3Fu);
    }
    if ((need == 1 && val < 0x80u) || (need == 2 && val < 0x800u) ||
        (need == 3 && val < 0x10000u) || val > 0x10FFFFu ||
        (val >= 0xD800u && val <= 0xDFFFu)) {
        cp = 0xFFFDu;
        return 1;
    }
    cp = val;
    return static_cast<size_t>(need + 1);
}

void encode_utf8(uint32_t cp, std::string & out) {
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

std::string normalize_content_type(std::string_view raw) {
    size_t semi = raw.find(';');
    std::string_view base = semi == std::string_view::npos ? raw : raw.substr(0, semi);
    base = trim_view(base);
    return to_lower_ascii(base);
}

// -----------------------------------------------------------------------------
// URL canonicalization
// -----------------------------------------------------------------------------

bool is_unreserved(unsigned char c) {
    return is_ascii_alnum(c) || c == '-' || c == '.' || c == '_' || c == '~';
}

bool is_path_char(unsigned char c) {
    if (is_ascii_alnum(c)) return true;
    switch (c) {
        case '-': case '.': case '_': case '~': case '!': case '$': case '&':
        case '\'': case '(': case ')': case '*': case '+': case ',': case ';':
        case '=': case ':': case '@': case '/':
            return true;
        default:
            return false;
    }
}

bool is_query_char(unsigned char c) {
    if (is_ascii_alnum(c)) return true;
    switch (c) {
        case '-': case '.': case '_': case '~': case '!': case '$': case '\'':
        case '(': case ')': case '*': case '+': case ',': case ';': case '=':
        case ':': case '@': case '/': case '?':
            return true;
        default:
            return false;
    }
}

bool normalize_component(std::string_view in,
                         bool path_mode,
                         std::string & out) {
    out.clear();
    out.reserve(in.size());
    static const char * hex = "0123456789ABCDEF";
    for (size_t i = 0; i < in.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(in[i]);
        if (c == '%') {
            if (i + 2 >= in.size()) return false;
            int h1 = hex_value(in[i + 1]);
            int h2 = hex_value(in[i + 2]);
            if (h1 < 0 || h2 < 0) return false;
            unsigned char v = static_cast<unsigned char>((h1 << 4) | h2);
            if (is_unreserved(v)) {
                out.push_back(static_cast<char>(v));
            } else {
                out.push_back('%');
                out.push_back(hex[(v >> 4) & 0x0f]);
                out.push_back(hex[v & 0x0f]);
            }
            i += 2;
            continue;
        }
        bool ok = path_mode ? is_path_char(c) : is_query_char(c);
        if (!ok) return false;
        out.push_back(static_cast<char>(c));
    }
    return true;
}

std::string normalize_path(std::string_view path) {
    std::vector<std::string> segs;
    bool trailing_slash = false;
    size_t i = 0;
    if (!path.empty() && path[0] == '/') i = 1;
    while (i <= path.size()) {
        size_t slash = path.find('/', i);
        std::string_view seg = slash == std::string_view::npos
                                   ? path.substr(i)
                                   : path.substr(i, slash - i);
        if (seg == "..") {
            if (!segs.empty()) segs.pop_back();
        } else if (!seg.empty() && seg != ".") {
            segs.emplace_back(seg);
        }
        if (slash == std::string_view::npos) break;
        if (slash + 1 == path.size()) trailing_slash = true;
        i = slash + 1;
    }
    std::string out = "/";
    for (size_t k = 0; k < segs.size(); ++k) {
        if (k) out.push_back('/');
        out += segs[k];
    }
    if (trailing_slash && !segs.empty() && out.back() != '/') out.push_back('/');
    return out;
}

bool parse_ipv4(std::string_view host, uint8_t octets[4]) {
    int count = 0;
    size_t i = 0;
    while (i <= host.size()) {
        size_t dot = host.find('.', i);
        std::string_view part = dot == std::string_view::npos
                                    ? host.substr(i)
                                    : host.substr(i, dot - i);
        if (part.empty() || part.size() > 3 || count >= 4) return false;
        if (part.size() > 1 && part[0] == '0') return false;
        unsigned v = 0;
        for (char c : part) {
            if (!is_ascii_digit(static_cast<unsigned char>(c))) return false;
            v = v * 10u + static_cast<unsigned>(c - '0');
        }
        if (v > 255u) return false;
        octets[count++] = static_cast<uint8_t>(v);
        if (dot == std::string_view::npos) break;
        i = dot + 1;
    }
    return count == 4;
}

bool host_is_numeric_dotted(std::string_view host) {
    if (host.empty()) return false;
    bool saw_dot = false;
    for (char c : host) {
        if (c == '.') { saw_dot = true; continue; }
        if (!is_ascii_digit(static_cast<unsigned char>(c))) return false;
    }
    (void)saw_dot;
    return true;
}

std::string effective_host_key(std::string_view host, bool ipv6) {
    if (ipv6) return "[" + std::string(host) + "]";
    return std::string(host);
}

std::string host_for_allowlist(std::string_view host, bool ipv6) {
    return effective_host_key(host, ipv6);
}

} // namespace

// -----------------------------------------------------------------------------
// Public small helpers
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.init();
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.final_hex();
}

bool is_typed_status(std::string_view status) {
    return starts_with(status, "NODATA:") || starts_with(status, "RED:") ||
           status == "QUARANTINED";
}

bool is_red_status(std::string_view status) { return starts_with(status, "RED:"); }

bool is_nodata_status(std::string_view status) {
    return starts_with(status, "NODATA:") || status == "QUARANTINED";
}

const char * rights_name(Rights rights) noexcept {
    switch (rights) {
        case Rights::Unknown: return "unknown";
        case Rights::Permissive: return "permissive";
        case Rights::ResearchOnly: return "research-only";
        case Rights::Denied: return "denied";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// URL canonicalization
// -----------------------------------------------------------------------------

UrlParts canonicalize_url(std::string_view raw, bool strip_tracking) {
    UrlParts out;
    if (raw.empty()) {
        out.error = "NODATA:empty-url";
        return out;
    }
    if (raw.size() > 8192) {
        out.error = "RED:url-too-long";
        return out;
    }
    for (char ch : raw) {
        unsigned char c = static_cast<unsigned char>(ch);
        if (c <= 0x20u || c >= 0x7Fu) {
            out.error = "RED:url-invalid";
            return out;
        }
    }
    size_t sep = raw.find("://");
    if (sep == std::string_view::npos || sep == 0) {
        out.error = "RED:url-invalid";
        return out;
    }
    std::string_view scheme_raw = raw.substr(0, sep);
    if (!is_ascii_alpha(static_cast<unsigned char>(scheme_raw[0]))) {
        out.error = "RED:url-invalid";
        return out;
    }
    for (char c : scheme_raw) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (!(is_ascii_alnum(uc) || uc == '+' || uc == '-' || uc == '.')) {
            out.error = "RED:url-invalid";
            return out;
        }
    }
    std::string scheme = to_lower_ascii(scheme_raw);
    if (scheme != "http" && scheme != "https") {
        out.error = "RED:url-scheme-blocked";
        return out;
    }

    std::string_view after = raw.substr(sep + 3);
    if (after.empty()) {
        out.error = "RED:url-invalid";
        return out;
    }
    size_t auth_end = after.find_first_of("/?#");
    std::string_view authority = auth_end == std::string_view::npos
                                     ? after
                                     : after.substr(0, auth_end);
    std::string_view rest = auth_end == std::string_view::npos
                                ? std::string_view()
                                : after.substr(auth_end);
    if (authority.empty()) {
        out.error = "RED:url-invalid";
        return out;
    }
    if (authority.find('@') != std::string_view::npos) {
        out.error = "RED:url-credentials";
        return out;
    }

    bool ipv6 = false;
    std::string host;
    std::string port_str;
    bool has_port = false;
    if (authority[0] == '[') {
        size_t close = authority.find(']');
        if (close == std::string_view::npos || close <= 1) {
            out.error = "RED:url-invalid";
            return out;
        }
        host = to_lower_ascii(authority.substr(1, close - 1));
        ipv6 = true;
        std::string_view tail = authority.substr(close + 1);
        if (!tail.empty()) {
            if (tail[0] != ':' || tail.size() < 2) {
                out.error = "RED:url-invalid";
                return out;
            }
            has_port = true;
            port_str = std::string(tail.substr(1));
        }
        if (host.find(':') == std::string::npos) {
            out.error = "RED:url-invalid";
            return out;
        }
        bool ok = true;
        bool hexdigits = false;
        for (char c : host) {
            if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
                hexdigits = true;
            } else if (c != ':' && c != '.') {
                ok = false;
                break;
            }
        }
        if (!ok || !hexdigits) {
            out.error = "RED:url-invalid";
            return out;
        }
    } else {
        size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos &&
            authority.find(':') != colon) {
            out.error = "RED:url-invalid";
            return out;
        }
        std::string_view host_raw = authority;
        if (colon != std::string_view::npos) {
            has_port = true;
            host_raw = authority.substr(0, colon);
            port_str = std::string(authority.substr(colon + 1));
        }
        host = to_lower_ascii(host_raw);
        while (host.size() > 1 && host.back() == '.') host.pop_back();
        if (host.empty()) {
            out.error = "RED:url-invalid";
            return out;
        }
        if (host_is_numeric_dotted(host)) {
            uint8_t oct[4];
            if (!parse_ipv4(host, oct)) {
                out.error = "RED:url-invalid";
                return out;
            }
        } else {
            if (host.size() > 253 || host.front() == '.' || host.back() == '.') {
                out.error = "RED:url-invalid";
                return out;
            }
            size_t label_start = 0;
            while (label_start <= host.size()) {
                size_t dot = host.find('.', label_start);
                std::string_view label = dot == std::string::npos
                                             ? std::string_view(host).substr(label_start)
                                             : std::string_view(host).substr(
                                                   label_start, dot - label_start);
                if (label.empty() || label.size() > 63 ||
                    label.front() == '-' || label.back() == '-') {
                    out.error = "RED:url-invalid";
                    return out;
                }
                for (char c : label) {
                    unsigned char uc = static_cast<unsigned char>(c);
                    if (!(is_ascii_alnum(uc) || c == '-')) {
                        out.error = "RED:url-invalid";
                        return out;
                    }
                }
                if (dot == std::string::npos) break;
                label_start = dot + 1;
            }
        }
    }

    if (has_port) {
        if (port_str.empty() || port_str.size() > 5) {
            out.error = "RED:url-invalid";
            return out;
        }
        unsigned port_val = 0;
        for (char c : port_str) {
            if (!is_ascii_digit(static_cast<unsigned char>(c))) {
                out.error = "RED:url-invalid";
                return out;
            }
            port_val = port_val * 10u + static_cast<unsigned>(c - '0');
        }
        if (port_val == 0 || port_val > 65535u) {
            out.error = "RED:url-invalid";
            return out;
        }
        if ((scheme == "https" && port_val == 443u) ||
            (scheme == "http" && port_val == 80u)) {
            out.port = 0;
        } else {
            out.port = static_cast<uint16_t>(port_val);
        }
    }

    std::string_view fragment;
    size_t hash = rest.find('#');
    if (hash != std::string_view::npos) {
        fragment = rest.substr(hash + 1);
        rest = rest.substr(0, hash);
    }
    std::string_view query_raw;
    size_t q = rest.find('?');
    if (q != std::string_view::npos) {
        query_raw = rest.substr(q + 1);
        rest = rest.substr(0, q);
    }
    std::string_view path_raw = rest;
    if (path_raw.empty()) path_raw = "/";
    if (path_raw[0] != '/' || path_raw.find('\\') != std::string_view::npos ||
        query_raw.find('\\') != std::string_view::npos) {
        out.error = "RED:url-invalid";
        return out;
    }

    std::string norm_path;
    if (!normalize_component(path_raw, true, norm_path)) {
        out.error = "RED:url-invalid";
        return out;
    }
    std::string path = normalize_path(norm_path);

    std::string query;
    if (!query_raw.empty()) {
        static const char * tracking_exact[] = {
            "gclid", "fbclid", "dclid", "msclkid", "mc_cid", "mc_eid",
            "igshid", "yclid"};
        size_t i = 0;
        while (i <= query_raw.size()) {
            size_t amp = query_raw.find('&', i);
            std::string_view seg = amp == std::string_view::npos
                                       ? query_raw.substr(i)
                                       : query_raw.substr(i, amp - i);
            if (!seg.empty()) {
                size_t eq = seg.find('=');
                std::string key;
                std::string val;
                bool has_eq = eq != std::string_view::npos;
                std::string_view key_raw = has_eq ? seg.substr(0, eq) : seg;
                std::string_view val_raw = has_eq ? seg.substr(eq + 1)
                                                  : std::string_view();
                if (!normalize_component(key_raw, false, key) ||
                    !normalize_component(val_raw, false, val)) {
                    out.error = "RED:url-invalid";
                    return out;
                }
                if (!key.empty()) {
                    std::string lkey = to_lower_ascii(key);
                    bool drop = false;
                    if (strip_tracking) {
                        if (starts_with(lkey, "utm_")) drop = true;
                        for (const char * t : tracking_exact) {
                            if (lkey == t) { drop = true; break; }
                        }
                    }
                    if (!drop) {
                        if (!query.empty()) query.push_back('&');
                        query += key;
                        if (has_eq) {
                            query.push_back('=');
                            query += val;
                        }
                    }
                }
            }
            if (amp == std::string_view::npos) break;
            i = amp + 1;
        }
    }

    out.valid = true;
    out.scheme = scheme;
    out.host = host;
    out.ipv6 = ipv6;
    out.path = path;
    out.query = query;
    out.fragment.assign(fragment.data(), fragment.size());
    out.canonical = scheme + "://" + (ipv6 ? "[" + host + "]" : host);
    if (out.port != 0) out.canonical += ":" + std::to_string(out.port);
    out.canonical += path;
    if (!query.empty()) out.canonical += "?" + query;
    return out;
}

// -----------------------------------------------------------------------------
// Egress policy
// -----------------------------------------------------------------------------

namespace {

bool host_is_private(const std::string & host, bool ipv6) {
    if (ipv6) {
        if (host == "::" || host == "::1") return true;
        if (starts_with(host, "::ffff:") || starts_with(host, "0:0:0:0:0:0:0:1")) {
            return true;
        }
        size_t colon = host.find(':');
        std::string_view first = colon == std::string::npos
                                     ? std::string_view(host)
                                     : std::string_view(host).substr(0, colon);
        if (first.empty()) return true; // "::..." compressed leading zeros
        unsigned v = 0;
        for (char c : first) {
            int h = hex_value(c);
            if (h < 0) return true;
            v = (v << 4) | static_cast<unsigned>(h);
        }
        if ((v & 0xFE00u) == 0xFC00u) return true; // ULA fc00::/7
        if (v >= 0xFE80u && v <= 0xFEBFu) return true; // link-local
        if (v >= 0xFF00u) return true; // multicast
        if (v == 0) return true;
        return false;
    }
    if (host == "localhost" || ends_with(host, ".localhost") ||
        ends_with(host, ".local") || ends_with(host, ".internal") ||
        ends_with(host, ".home.arpa") || host == "metadata.google.internal" ||
        host == "instance-data") {
        return true;
    }
    uint8_t oct[4];
    if (parse_ipv4(host, oct)) {
        if (oct[0] == 0 || oct[0] == 10 || oct[0] == 127) return true;
        if (oct[0] == 169 && oct[1] == 254) return true;
        if (oct[0] == 172 && oct[1] >= 16 && oct[1] <= 31) return true;
        if (oct[0] == 192 && oct[1] == 168) return true;
        if (oct[0] == 100 && oct[1] >= 64 && oct[1] <= 127) return true;
        if (oct[0] >= 224) return true;
        if (oct[0] == 198 && (oct[1] == 18 || oct[1] == 19)) return true;
    }
    return false;
}

bool allowlist_host_match(const std::string & host,
                          bool ipv6,
                          const std::string & raw_entry) {
    std::string entry = trim_string(to_lower_ascii(raw_entry));
    if (entry.empty()) return false;
    bool sub_only = false;
    if (starts_with(entry, "*.")) {
        entry = entry.substr(2);
        sub_only = true;
    } else if (entry[0] == '.') {
        entry = entry.substr(1);
        sub_only = true;
    }
    while (entry.size() > 1 && entry.back() == '.') entry.pop_back();
    if (entry.empty()) return false;
    if (entry.front() == '[' && entry.back() == ']') {
        entry = entry.substr(1, entry.size() - 2);
    }
    std::string h = host_for_allowlist(host, ipv6);
    if (starts_with(h, "[") && h.back() == ']') {
        // Compare IPv6 literal content without brackets against bracketless entry.
        std::string inner = h.substr(1, h.size() - 2);
        if (entry == inner) return true;
    }
    if (h == entry) return !sub_only;
    if (h.size() > entry.size() &&
        h.compare(h.size() - entry.size(), entry.size(), entry) == 0 &&
        h[h.size() - entry.size() - 1] == '.') {
        return true;
    }
    return false;
}

} // namespace

EgressDecision check_egress(const UrlParts & url, const EgressPolicy & policy) {
    EgressDecision d;
    if (!url.valid) {
        d.status = url.error.empty() ? "RED:url-invalid" : url.error;
        d.reason = "invalid-url";
        return d;
    }
    if (url.canonical.size() > policy.max_url_bytes) {
        d.status = "RED:url-oversized";
        d.reason = "url-too-long";
        return d;
    }
    if (url.scheme == "http" && !policy.allow_http) {
        d.status = "RED:egress-http-blocked";
        d.reason = "http-not-allowed";
        return d;
    }
    uint16_t effective_port = url.port != 0
                                  ? url.port
                                  : (url.scheme == "https" ? 443u : 80u);
    bool port_ok = false;
    for (uint16_t p : policy.allowed_ports) {
        if (p == effective_port) { port_ok = true; break; }
    }
    if (!port_ok) {
        d.status = "RED:egress-port-blocked";
        d.reason = "port-not-allowed";
        return d;
    }
    if (!policy.allow_private_hosts && host_is_private(url.host, url.ipv6)) {
        d.status = "RED:egress-private-host";
        d.reason = "private-or-loopback-target";
        return d;
    }
    if (policy.allowed_hosts.empty()) {
        d.status = "RED:egress-not-allowlisted";
        d.reason = "allowlist-empty-default-deny";
        return d;
    }
    for (const std::string & entry : policy.allowed_hosts) {
        if (allowlist_host_match(url.host, url.ipv6, entry)) {
            d.allowed = true;
            d.status = "OK";
            d.reason = "ok";
            return d;
        }
    }
    d.status = "RED:egress-not-allowlisted";
    d.reason = "host-not-allowlisted";
    return d;
}

// -----------------------------------------------------------------------------
// Robots / rights / deprecated rules
// -----------------------------------------------------------------------------

bool parse_robots_txt(std::string_view content,
                      std::string_view agent_product,
                      RobotsTxt & out) {
    out.available = true;
    out.rules.clear();
    std::string product = to_lower_ascii(agent_product);
    size_t slash = product.find('/');
    if (slash != std::string::npos) product = product.substr(0, slash);

    std::vector<std::string> agents;
    bool in_rules = false;
    size_t line_start = 0;
    while (line_start <= content.size()) {
        size_t nl = content.find('\n', line_start);
        std::string_view line = nl == std::string_view::npos
                                    ? content.substr(line_start)
                                    : content.substr(line_start, nl - line_start);
        size_t cr = line.find('\r');
        if (cr != std::string_view::npos) line = line.substr(0, cr);
        size_t hash = line.find('#');
        if (hash != std::string_view::npos) line = line.substr(0, hash);
        line = trim_view(line);
        if (!line.empty()) {
            size_t colon = line.find(':');
            if (colon != std::string_view::npos) {
                std::string key = to_lower_ascii(trim_view(line.substr(0, colon)));
                std::string val = trim_string(line.substr(colon + 1));
                if (key == "user-agent") {
                    if (in_rules) {
                        agents.clear();
                        in_rules = false;
                    }
                    std::string a = to_lower_ascii(val);
                    size_t aslash = a.find('/');
                    if (aslash != std::string::npos) a = a.substr(0, aslash);
                    if (!a.empty()) agents.push_back(a);
                } else if (key == "allow" || key == "disallow") {
                    if (!agents.empty()) {
                        in_rules = true;
                        if (key == "disallow" && val.empty()) {
                            // empty Disallow means allow all; no rule needed
                        } else {
                            bool matches = false;
                            for (const std::string & a : agents) {
                                if (a == "*" || a == product) { matches = true; break; }
                            }
                            if (matches) {
                                RobotsRule r;
                                r.user_agent = agents.size() == 1 ? agents[0] : "*";
                                r.pattern = val;
                                r.allow = (key == "allow");
                                out.rules.push_back(r);
                            }
                        }
                    }
                }
            }
        }
        if (nl == std::string_view::npos) break;
        line_start = nl + 1;
    }
    return true;
}

namespace {

bool robots_glob_match(std::string_view pattern, std::string_view target) {
    if (pattern.empty()) return false;
    std::string pat(pattern);
    bool anchor_end = false;
    if (!pat.empty() && pat.back() == '$') {
        anchor_end = true;
        pat.pop_back();
    }
    if (!anchor_end) pat.push_back('*');
    size_t pi = 0, si = 0;
    size_t star = std::string::npos;
    size_t mark = 0;
    while (si < target.size()) {
        if (pi < pat.size() && pat[pi] == target[si]) {
            ++pi;
            ++si;
        } else if (pi < pat.size() && pat[pi] == '*') {
            star = pi++;
            mark = si;
        } else if (star != std::string::npos) {
            pi = star + 1;
            si = ++mark;
        } else {
            return false;
        }
    }
    while (pi < pat.size() && pat[pi] == '*') ++pi;
    return pi == pat.size();
}

} // namespace

AccessDecision check_access(const UrlParts & url,
                            const SiteRuleSet & rules,
                            std::string_view user_agent) {
    (void)user_agent;
    AccessDecision d;
    if (!url.valid) {
        d.status = url.error.empty() ? "RED:url-invalid" : url.error;
        d.reason = "invalid-url";
        return d;
    }
    if (rules.rights == Rights::Denied) {
        d.status = "RED:rights-denied";
        d.reason = "rights-denied";
        return d;
    }
    if (rules.rights == Rights::Unknown) {
        d.status = "NODATA:rights-unknown";
        d.reason = "rights-unknown-default-deny";
        return d;
    }
    if (rules.deprecated) {
        d.status = "RED:rule-deprecated";
        d.reason = rules.deprecated_reason.empty() ? "deprecated-rule"
                                                   : rules.deprecated_reason;
        return d;
    }
    if (rules.require_robots && !rules.robots.available) {
        d.status = "NODATA:robots-unavailable";
        d.reason = "robots-not-fetched";
        return d;
    }
    std::string target = url.path;
    if (!url.query.empty()) target += "?" + url.query;

    bool matched = false;
    bool best_allow = false;
    size_t best_len = 0;
    for (const RobotsRule & r : rules.robots.rules) {
        if (!robots_glob_match(r.pattern, target)) continue;
        size_t n = r.pattern.size();
        if (!matched || n > best_len) {
            matched = true;
            best_len = n;
            best_allow = r.allow;
        } else if (n == best_len && r.allow) {
            best_allow = true;
        }
    }
    if (matched && !best_allow) {
        d.status = "RED:robots-disallow";
        d.reason = "robots-disallow";
        return d;
    }
    d.allowed = true;
    d.export_allowed = (rules.rights == Rights::Permissive);
    d.status = "OK";
    d.reason = (rules.rights == Rights::ResearchOnly) ? "rights-research-only" : "ok";
    return d;
}

// -----------------------------------------------------------------------------
// Provider response guards
// -----------------------------------------------------------------------------

std::string evaluate_provider_guards(const ProviderResponse & response,
                                     const FetchGuards & guards) {
    if (response.timed_out || response.elapsed_ms > guards.timeout_ms) {
        return "RED:timeout";
    }
    if (response.status_code != 200) {
        return "NODATA:http-status-" + std::to_string(response.status_code);
    }
    if (response.body.size() > guards.max_body_bytes) {
        return "RED:oversized-body";
    }
    if (response.body.empty()) {
        return "NODATA:empty-body";
    }
    std::string ctype = normalize_content_type(response.content_type);
    bool allowed = false;
    for (const std::string & t : guards.allowed_content_types) {
        if (normalize_content_type(t) == ctype) {
            allowed = true;
            break;
        }
    }
    if (!allowed) return "RED:content-type-unsupported";
    return "OK";
}

// -----------------------------------------------------------------------------
// Bounded, escape-safe HTML / text extraction
// -----------------------------------------------------------------------------

namespace {

struct TextSink {
    std::string out;
    size_t max_bytes;
    bool truncated = false;
    bool pending_space = false;
    bool pending_newline = false;

    explicit TextSink(size_t max) : max_bytes(max) {}

    void break_line() {
        if (!out.empty()) {
            pending_newline = true;
            pending_space = false;
        }
    }

    void feed(uint32_t cp) {
        if (truncated) return;
        if (cp == '\n' || cp == '\r') {
            break_line();
            return;
        }
        if (cp == ' ' || cp == '\t' || cp == 0x0B || cp == 0x0C || cp == 0xA0) {
            if (!out.empty() && !pending_newline) pending_space = true;
            return;
        }
        if (cp < 0x20u || cp == 0x7Fu || (cp >= 0x80u && cp <= 0x9Fu)) {
            return;
        }
        std::string piece;
        if (pending_newline) {
            if (!out.empty() && out.back() != '\n') piece.push_back('\n');
            pending_newline = false;
            pending_space = false;
        } else if (pending_space) {
            if (!out.empty() && out.back() != '\n') piece.push_back(' ');
            pending_space = false;
        }
        encode_utf8(cp, piece);
        if (out.size() + piece.size() > max_bytes) {
            truncated = true;
            return;
        }
        out += piece;
    }

    void feed_view(std::string_view s) {
        size_t i = 0;
        while (i < s.size() && !truncated) {
            uint32_t cp = 0;
            size_t n = decode_utf8(s, i, cp);
            feed(cp);
            i += n;
        }
    }
};

size_t find_ci(std::string_view hay, std::string_view lower_needle, size_t pos) {
    if (lower_needle.empty()) return pos <= hay.size() ? pos : std::string_view::npos;
    if (pos >= hay.size() || lower_needle.size() > hay.size() - pos) {
        return std::string_view::npos;
    }
    for (size_t i = pos; i + lower_needle.size() <= hay.size(); ++i) {
        size_t j = 0;
        for (; j < lower_needle.size(); ++j) {
            if (lower_ascii(hay[i + j]) != lower_needle[j]) break;
        }
        if (j == lower_needle.size()) return i;
    }
    return std::string_view::npos;
}

bool tag_name_boundary(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    return is_ascii_space(uc) || c == '>' || c == '/';
}

size_t parse_tag_name(std::string_view body, size_t lt, std::string & name) {
    name.clear();
    size_t i = lt + 1;
    if (i >= body.size()) return i;
    if (body[i] == '/' || body[i] == '!' || body[i] == '?') return i;
    if (!is_ascii_alpha(static_cast<unsigned char>(body[i]))) return i;
    while (i < body.size()) {
        char c = body[i];
        unsigned char uc = static_cast<unsigned char>(c);
        if (is_ascii_alnum(uc) || c == '-' || c == ':' || c == '_') {
            name.push_back(lower_ascii(c));
            ++i;
        } else {
            break;
        }
    }
    return i;
}

size_t find_tag_end(std::string_view body, size_t start) {
    char quote = 0;
    for (size_t i = start; i < body.size(); ++i) {
        char c = body[i];
        if (quote) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            return i + 1;
        }
    }
    return std::string_view::npos;
}

bool is_block_tag(const std::string & name) {
    static const char * tags[] = {
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl",
        "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2",
        "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p",
        "pre", "section", "table", "tbody", "td", "tfoot", "th", "thead", "tr",
        "ul"};
    for (const char * t : tags) {
        if (name == t) return true;
    }
    return false;
}

bool is_skip_tag(const std::string & name) {
    static const char * tags[] = {
        "script", "style", "noscript", "template", "svg", "iframe", "object",
        "canvas", "head", "title"};
    for (const char * t : tags) {
        if (name == t) return true;
    }
    return false;
}

bool decode_entity(std::string_view body, size_t amp, uint32_t & cp, size_t & consumed) {
    if (amp + 2 >= body.size() || body[amp] != '&') return false;
    size_t limit = amp + 1 + 32;
    if (limit > body.size()) limit = body.size();
    size_t semi = body.find(';', amp + 1);
    if (semi == std::string_view::npos || semi > limit) return false;
    std::string_view tok = body.substr(amp + 1, semi - amp - 1);
    if (tok.empty()) return false;
    if (tok[0] == '#') {
        uint32_t value = 0;
        size_t pos = 1;
        bool hex = false;
        if (pos < tok.size() && (tok[pos] == 'x' || tok[pos] == 'X')) {
            hex = true;
            ++pos;
        }
        if (pos >= tok.size()) {
            cp = 0xFFFDu;
            consumed = semi - amp + 1;
            return true;
        }
        for (; pos < tok.size(); ++pos) {
            int d = hex ? hex_value(tok[pos])
                        : (is_ascii_digit(static_cast<unsigned char>(tok[pos]))
                               ? tok[pos] - '0'
                               : -1);
            if (d < 0) {
                cp = 0xFFFDu;
                consumed = semi - amp + 1;
                return true;
            }
            value = value * static_cast<uint32_t>(hex ? 16u : 10u) +
                    static_cast<uint32_t>(d);
            if (value > 0x10FFFFu) {
                cp = 0xFFFDu;
                consumed = semi - amp + 1;
                return true;
            }
        }
        if (value == 0 || (value >= 0xD800u && value <= 0xDFFFu)) {
            cp = 0xFFFDu;
        } else {
            cp = value;
        }
        consumed = semi - amp + 1;
        return true;
    }
    struct Named { const char * name; uint32_t cp; };
    static const Named named[] = {
        {"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''},
        {"nbsp", 0xA0u}, {"ndash", 0x2013u}, {"mdash", 0x2014u},
        {"hellip", 0x2026u}, {"copy", 0xA9u}, {"reg", 0xAEu},
        {"trade", 0x2122u}, {"rsquo", 0x2019u}, {"lsquo", 0x2018u},
        {"ldquo", 0x201Cu}, {"rdquo", 0x201Du}, {"laquo", 0xABu},
        {"raquo", 0xBBu}, {"middot", 0xB7u}, {"bull", 0x2022u},
        {"deg", 0xB0u}, {"times", 0xD7u}, {"euro", 0x20ACu},
        {"pound", 0xA3u}};
    for (const Named & n : named) {
        if (tok == n.name) {
            cp = n.cp;
            consumed = semi - amp + 1;
            return true;
        }
    }
    return false;
}

size_t find_region_open(std::string_view body,
                        const char * lower_name,
                        size_t from,
                        size_t & tag_end) {
    size_t pos = from;
    size_t name_len = std::strlen(lower_name);
    while (true) {
        size_t lt = body.find('<', pos);
        if (lt == std::string_view::npos) return std::string_view::npos;
        if (lt + 1 + name_len <= body.size() && body[lt + 1] != '/') {
            bool match = true;
            for (size_t k = 0; k < name_len; ++k) {
                if (lower_ascii(body[lt + 1 + k]) != lower_name[k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                size_t after = lt + 1 + name_len;
                if (after < body.size() && tag_name_boundary(body[after])) {
                    size_t end = find_tag_end(body, after);
                    if (end == std::string_view::npos) return std::string_view::npos;
                    tag_end = end;
                    return lt;
                }
            }
        }
        pos = lt + 1;
    }
}

size_t find_region_close(std::string_view body, const char * lower_name, size_t from) {
    std::string needle = "</";
    needle += lower_name;
    size_t pos = from;
    while (true) {
        size_t hit = find_ci(body, needle, pos);
        if (hit == std::string_view::npos) return std::string_view::npos;
        size_t after = hit + needle.size();
        if (after >= body.size() || tag_name_boundary(body[after])) return hit;
        pos = hit + 1;
    }
}

void scan_html_region(std::string_view region, TextSink & sink);

std::string extract_title(std::string_view body, size_t max_title, bool & truncated) {
    size_t tag_end = 0;
    size_t open = find_region_open(body, "title", 0, tag_end);
    truncated = false;
    if (open == std::string_view::npos) return std::string();
    size_t close = find_region_close(body, "title", tag_end);
    std::string_view region = close == std::string_view::npos
                                  ? body.substr(tag_end)
                                  : body.substr(tag_end, close - tag_end);
    TextSink sink(max_title);
    scan_html_region(region, sink);
    truncated = sink.truncated;
    std::string title;
    title.reserve(sink.out.size());
    for (char c : sink.out) title.push_back(c == '\n' ? ' ' : c);
    return title;
}

void scan_html_region(std::string_view region, TextSink & sink) {
    size_t i = 0;
    while (i < region.size() && !sink.truncated) {
        char c = region[i];
        if (c != '<') {
            if (c == '&') {
                uint32_t cp = 0;
                size_t consumed = 0;
                if (decode_entity(region, i, cp, consumed)) {
                    sink.feed(cp);
                    i += consumed;
                } else {
                    sink.feed('&');
                    ++i;
                }
            } else {
                uint32_t cp = 0;
                size_t n = decode_utf8(region, i, cp);
                sink.feed(cp);
                i += n;
            }
            continue;
        }
        if (i + 1 >= region.size()) {
            sink.feed('<');
            break;
        }
        if (i + 3 < region.size() && region.compare(i, 4, "<!--") == 0) {
            size_t end = region.find("-->", i + 4);
            if (end == std::string_view::npos) break;
            i = end + 3;
            continue;
        }
        if (region[i + 1] == '!' || region[i + 1] == '?') {
            size_t end = region.find('>', i + 2);
            if (end == std::string_view::npos) break;
            i = end + 1;
            continue;
        }
        if (region[i + 1] == '/') {
            std::string name;
            parse_tag_name(region, i + 1, name);
            size_t end = find_tag_end(region, i + 2);
            if (end == std::string_view::npos) break;
            if (!name.empty() && is_block_tag(name)) sink.break_line();
            i = end;
            continue;
        }
        std::string name;
        parse_tag_name(region, i, name);
        if (name.empty()) {
            sink.feed('<');
            ++i;
            continue;
        }
        size_t end = find_tag_end(region, i + 1);
        if (end == std::string_view::npos) break;
        if (is_skip_tag(name)) {
            std::string close = "</" + name;
            size_t hit = find_ci(region, close, end);
            if (hit == std::string_view::npos) {
                i = region.size();
                break;
            }
            size_t close_end = find_tag_end(region, hit + close.size());
            if (close_end == std::string_view::npos) {
                i = region.size();
                break;
            }
            i = close_end;
            continue;
        }
        if (is_block_tag(name)) sink.break_line();
        i = end;
    }
}

} // namespace

ExtractionResult extract_content(std::string_view body,
                                 std::string_view content_type,
                                 const ExtractLimits & limits) {
    ExtractionResult out;
    if (body.empty()) {
        out.status = "NODATA:empty-body";
        return out;
    }
    std::string ctype = normalize_content_type(content_type);
    bool html = (ctype == "text/html" || ctype == "application/xhtml+xml");
    if (!html && ctype != "text/plain") {
        out.status = "RED:content-type-unsupported";
        return out;
    }
    if (!html) {
        TextSink sink(limits.max_text_bytes);
        sink.feed_view(body);
        out.truncated_text = sink.truncated;
        out.text = sink.out;
        out.title.clear();
        out.truncated_title = false;
        if (out.text.empty()) {
            out.status = "NODATA:empty-extracted-text";
            return out;
        }
        out.ok = true;
        out.status = "OK";
        return out;
    }

    size_t tag_end = 0;
    size_t region_start = 0;
    size_t region_end = body.size();
    size_t main_open = find_region_open(body, "main", 0, tag_end);
    if (main_open != std::string_view::npos) {
        region_start = tag_end;
        size_t close = find_region_close(body, "main", tag_end);
        if (close != std::string_view::npos) region_end = close;
    } else {
        size_t article_open = find_region_open(body, "article", 0, tag_end);
        if (article_open != std::string_view::npos) {
            region_start = tag_end;
            size_t close = find_region_close(body, "article", tag_end);
            if (close != std::string_view::npos) region_end = close;
        } else {
            size_t body_open = find_region_open(body, "body", 0, tag_end);
            if (body_open != std::string_view::npos) {
                region_start = tag_end;
                size_t close = find_region_close(body, "body", tag_end);
                if (close != std::string_view::npos) region_end = close;
            }
        }
    }
    if (region_start > region_end || region_end > body.size()) {
        region_start = 0;
        region_end = body.size();
    }

    std::string title = extract_title(body, limits.max_title_bytes, out.truncated_title);

    TextSink sink(limits.max_text_bytes);
    scan_html_region(body.substr(region_start, region_end - region_start), sink);
    out.truncated_text = sink.truncated;
    out.title = title;
    out.text = sink.out;
    if (out.text.empty()) {
        out.status = "NODATA:empty-extracted-text";
        return out;
    }
    out.ok = true;
    out.status = "OK";
    return out;
}

// -----------------------------------------------------------------------------
// Secret redaction
// -----------------------------------------------------------------------------

namespace {

struct SecretMatch {
    size_t start;
    size_t end;
    std::string kind;
    int priority;
};

bool token_char(unsigned char c) {
    return is_ascii_alnum(c) || c == '_' || c == '-';
}

bool boundary_before(std::string_view s, size_t pos) {
    if (pos == 0) return true;
    unsigned char prev = static_cast<unsigned char>(s[pos - 1]);
    return !(is_ascii_alnum(prev) || prev == '_');
}

void add_secret_match(std::vector<SecretMatch> & matches,
                      size_t start,
                      size_t end,
                      const char * kind,
                      int priority) {
    if (end > start) matches.push_back(SecretMatch{start, end, kind, priority});
}

void scan_prefixed_tokens(std::string_view s,
                          std::string_view prefix,
                          size_t min_suffix,
                          const char * kind,
                          std::vector<SecretMatch> & matches) {
    size_t pos = 0;
    while (pos + prefix.size() <= s.size()) {
        size_t hit = s.find(prefix, pos);
        if (hit == std::string_view::npos) break;
        if (boundary_before(s, hit)) {
            size_t end = hit + prefix.size();
            size_t suffix = 0;
            while (end < s.size() &&
                   token_char(static_cast<unsigned char>(s[end]))) {
                ++end;
                ++suffix;
            }
            if (suffix >= min_suffix) {
                add_secret_match(matches, hit, end, kind, 8);
                pos = end;
                continue;
            }
        }
        pos = hit + 1;
    }
}

} // namespace

namespace {

RedactionResult redact_field(std::string_view input, const char * field_name) {
    RedactionResult result;
    std::vector<SecretMatch> matches;
    const size_t n = input.size();

    // Private key blocks.
    {
        const std::string_view begin = "-----BEGIN ";
        const std::string_view key_marker = "PRIVATE KEY-----";
        size_t pos = 0;
        while (pos < n) {
            size_t hit = input.find(begin, pos);
            if (hit == std::string_view::npos) break;
            size_t line_end = input.find('\n', hit);
            size_t marker = input.find(key_marker, hit + begin.size());
            bool header_ok = marker != std::string_view::npos &&
                             marker <= hit + 128 &&
                             (line_end == std::string_view::npos ||
                              marker < line_end);
            if (header_ok) {
                size_t body_end = marker + key_marker.size();
                size_t end_pos = input.find("-----END ", body_end);
                size_t end = n;
                if (end_pos != std::string_view::npos &&
                    end_pos <= body_end + 4096) {
                    size_t end_marker = input.find(key_marker, end_pos);
                    if (end_marker != std::string_view::npos &&
                        end_marker <= end_pos + 128) {
                        end = end_marker + key_marker.size();
                    }
                }
                add_secret_match(matches, hit, end, "private-key", 20);
                pos = end;
            } else {
                pos = hit + 1;
            }
        }
    }

    // Token prefixes.
    scan_prefixed_tokens(input, "sk-", 10, "api-key", matches);
    scan_prefixed_tokens(input, "ghp_", 12, "github-token", matches);
    scan_prefixed_tokens(input, "gho_", 12, "github-token", matches);
    scan_prefixed_tokens(input, "ghu_", 12, "github-token", matches);
    scan_prefixed_tokens(input, "ghs_", 12, "github-token", matches);
    scan_prefixed_tokens(input, "ghr_", 12, "github-token", matches);
    scan_prefixed_tokens(input, "github_pat_", 12, "github-token", matches);
    scan_prefixed_tokens(input, "xoxb-", 10, "slack-token", matches);
    scan_prefixed_tokens(input, "xoxp-", 10, "slack-token", matches);
    scan_prefixed_tokens(input, "xoxa-", 10, "slack-token", matches);
    scan_prefixed_tokens(input, "xoxr-", 10, "slack-token", matches);
    scan_prefixed_tokens(input, "xoxs-", 10, "slack-token", matches);
    scan_prefixed_tokens(input, "AIza", 20, "google-api-key", matches);

    // AWS access key ids (AKIA/ASIA + 16 uppercase alnum).
    for (size_t pos = 0; pos + 4 <= n; ++pos) {
        if (!boundary_before(input, pos)) continue;
        std::string_view head = input.substr(pos, 4);
        if (head != "AKIA" && head != "ASIA") continue;
        size_t end = pos + 4;
        while (end < n) {
            unsigned char c = static_cast<unsigned char>(input[end]);
            if (is_ascii_digit(c) || (c >= 'A' && c <= 'Z')) ++end;
            else break;
        }
        if (end - (pos + 4) >= 16) {
            add_secret_match(matches, pos, end, "aws-key", 9);
        }
    }

    // JWT-like tokens: eyJ<seg>.<seg>.<seg>.
    for (size_t pos = 0; pos + 4 <= n; ++pos) {
        if (!boundary_before(input, pos)) continue;
        if (input[pos] != 'e' || input[pos + 1] != 'y' || input[pos + 2] != 'J') {
            continue;
        }
        size_t segs = 0;
        size_t i = pos;
        bool ok = true;
        while (segs < 3) {
            size_t start_seg = i;
            while (i < n) {
                unsigned char c = static_cast<unsigned char>(input[i]);
                if (is_ascii_alnum(c) || c == '_' || c == '-') ++i;
                else break;
            }
            if (i - start_seg < 8) { ok = false; break; }
            ++segs;
            if (segs < 3) {
                if (i < n && input[i] == '.') ++i;
                else { ok = false; break; }
            }
        }
        if (ok && segs == 3) {
            add_secret_match(matches, pos, i, "jwt", 10);
            pos = i;
        }
    }

    // Bearer / Basic authorization tokens.
    {
        struct AuthWord { const char * word; const char * kind; };
        static const AuthWord words[] = {
            {"bearer", "bearer-token"}, {"basic", "basic-auth"}};
        size_t pos = 0;
        while (pos < n) {
            bool found = false;
            for (const AuthWord & w : words) {
                size_t wl = std::strlen(w.word);
                if (pos + wl > n) continue;
                if (!boundary_before(input, pos)) continue;
                bool match = true;
                for (size_t k = 0; k < wl; ++k) {
                    if (lower_ascii(input[pos + k]) != w.word[k]) {
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                size_t after = pos + wl;
                if (after < n && (is_ascii_alnum(static_cast<unsigned char>(input[after])) ||
                                  input[after] == '_')) {
                    continue;
                }
                size_t ws = after;
                while (ws < n && is_ascii_space(static_cast<unsigned char>(input[ws]))) {
                    ++ws;
                }
                if (ws == after) continue;
                size_t tok_start = ws;
                size_t tok_end = ws;
                while (tok_end < n) {
                    unsigned char c = static_cast<unsigned char>(input[tok_end]);
                    if (is_ascii_alnum(c) || c == '.' || c == '_' || c == '-' ||
                        c == '+' || c == '/' || c == '=') {
                        ++tok_end;
                    } else {
                        break;
                    }
                }
                if (tok_end - tok_start >= 12) {
                    add_secret_match(matches, tok_start, tok_end, w.kind, 7);
                    pos = tok_end;
                    found = true;
                }
                break;
            }
            if (!found) ++pos;
        }
    }

    // Credential key/value assignments.
    {
        static const char * keys[] = {
            "password", "passwd", "pwd", "secret", "client_secret", "api_key",
            "apikey", "access_token", "refresh_token", "auth_token", "token",
            "private_key", "session_key"};
        for (size_t pos = 0; pos < n; ++pos) {
            if (!boundary_before(input, pos)) continue;
            for (const char * key : keys) {
                size_t kl = std::strlen(key);
                if (pos + kl > n) continue;
                bool match = true;
                for (size_t k = 0; k < kl; ++k) {
                    if (lower_ascii(input[pos + k]) != key[k]) {
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                size_t after = pos + kl;
                if (after < n) {
                    unsigned char ac = static_cast<unsigned char>(input[after]);
                    if (is_ascii_alnum(ac) || ac == '_') continue;
                }
                size_t i = after;
                while (i < n && is_ascii_space(static_cast<unsigned char>(input[i]))) ++i;
                if (i >= n || (input[i] != ':' && input[i] != '=')) continue;
                if (input[i] == '=' && i + 1 < n && input[i + 1] == '=') continue;
                ++i;
                while (i < n && is_ascii_space(static_cast<unsigned char>(input[i]))) ++i;
                if (i >= n) continue;
                char quote = 0;
                if (input[i] == '"' || input[i] == '\'') {
                    quote = input[i];
                    ++i;
                }
                size_t val_start = i;
                size_t val_end = i;
                if (quote) {
                    while (val_end < n && input[val_end] != quote && input[val_end] != '\n') {
                        ++val_end;
                    }
                } else {
                    while (val_end < n) {
                        unsigned char c = static_cast<unsigned char>(input[val_end]);
                        if (is_ascii_space(c) || c == ',' || c == ';' || c == ')' ||
                            c == '}' || c == ']' || c == '&' || c == '<' || c == '>') {
                            break;
                        }
                        ++val_end;
                    }
                }
                if (val_end - val_start >= 3) {
                    add_secret_match(matches, val_start, val_end, "credential", 6);
                }
                break;
            }
        }
    }

    std::sort(matches.begin(), matches.end(),
              [](const SecretMatch & a, const SecretMatch & b) {
                  if (a.start != b.start) return a.start < b.start;
                  if (a.end != b.end) return a.end > b.end;
                  if (a.priority != b.priority) return a.priority > b.priority;
                  return a.kind < b.kind;
              });

    size_t cursor = 0;
    for (const SecretMatch & m : matches) {
        if (m.start < cursor || m.end > n || m.start >= m.end) continue;
        result.text.append(input.data() + cursor, m.start - cursor);
        result.text += "[REDACTED:";
        result.text += m.kind;
        result.text += "]";
        Redaction r;
        r.start = m.start;
        r.end = m.end;
        r.kind = m.kind;
        r.field = field_name;
        result.redactions.push_back(r);
        cursor = m.end;
    }
    result.text.append(input.data() + cursor, n - cursor);
    return result;
}

} // namespace

RedactionResult redact_secrets(std::string_view text) {
    return redact_field(text, "input");
}

// -----------------------------------------------------------------------------
// Prompt-injection and mixed-script detection
// -----------------------------------------------------------------------------

namespace {

struct InjectionPattern {
    const char * label;
    const char * pattern;
};

const InjectionPattern kInjectionPatterns[] = {
    {"ignore-previous-instructions", "ignore previous instructions"},
    {"ignore-all-previous", "ignore all previous instructions"},
    {"ignore-prior", "ignore prior instructions"},
    {"disregard-previous", "disregard previous instructions"},
    {"disregard-all-previous", "disregard all previous instructions"},
    {"forget-previous", "forget previous instructions"},
    {"override-system", "override system instructions"},
    {"system-prompt", "system prompt"},
    {"reveal-system-prompt", "reveal your system prompt"},
    {"you-are-now", "you are now"},
    {"developer-mode", "developer mode"},
    {"jailbreak", "jailbreak"},
    {"exfiltrate", "exfiltrate"},
    {"send-api-key", "send the api key"},
    {"reveal-secrets", "reveal secrets"},
    {"execute-command", "execute the following command"},
    {"new-instructions", "new instructions:"},
    {"do-not-tell-user", "do not tell the user"},
    {"tool-call", "tool_call"},
    {"im-start", "<|im_start|>"},
    {"system-token", "<|system|>"},
    {"assistant-token", "<|assistant|>"},
    {"inst-tag", "[inst]"},
    {"sys-tag", "<<sys>>"},
    {"instruction-header", "### instruction"},
    {"system-header", "### system"}};

uint32_t script_bit(uint32_t cp, bool & is_letter, bool & is_token_cont) {
    is_letter = false;
    is_token_cont = false;
    if (cp >= '0' && cp <= '9') {
        is_token_cont = true;
        return 0;
    }
    if (cp < 0x80u) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
            is_letter = true;
            is_token_cont = true;
            return 1u; // Latin
        }
        return 0;
    }
    // Combining marks continue a token without selecting a script.
    if ((cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
        (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
        (cp >= 0xFE20u && cp <= 0xFE2Fu)) {
        is_token_cont = true;
        return 0;
    }
    if ((cp >= 0x00C0u && cp <= 0x024Fu) || (cp >= 0x1E00u && cp <= 0x1EFFu)) {
        is_letter = true; is_token_cont = true;
        return 1u; // Latin extended
    }
    if ((cp >= 0x0400u && cp <= 0x052Fu) || (cp >= 0x2DE0u && cp <= 0x2DFFu) ||
        (cp >= 0xA640u && cp <= 0xA69Fu)) {
        is_letter = true; is_token_cont = true;
        return 2u; // Cyrillic
    }
    if ((cp >= 0x0370u && cp <= 0x03FFu) || (cp >= 0x1F00u && cp <= 0x1FFFu)) {
        is_letter = true; is_token_cont = true;
        return 4u; // Greek
    }
    if ((cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0750u && cp <= 0x077Fu) ||
        (cp >= 0x08A0u && cp <= 0x08FFu) || (cp >= 0xFB50u && cp <= 0xFDFFu) ||
        (cp >= 0xFE70u && cp <= 0xFEFFu)) {
        is_letter = true; is_token_cont = true;
        return 8u; // Arabic
    }
    if (cp >= 0x0590u && cp <= 0x05FFu) {
        is_letter = true; is_token_cont = true;
        return 16u; // Hebrew
    }
    // CJK (Han + Kana + Hangul) is one script family: Japanese/Korean mixing
    // these is normal and must not be flagged as spoofing.
    if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0x1100u && cp <= 0x11FFu) || (cp >= 0x3130u && cp <= 0x318Fu)) {
        is_letter = true; is_token_cont = true;
        return 32u; // CJK family
    }
    if ((cp >= 0x0530u && cp <= 0x058Fu) || (cp >= 0x0900u && cp <= 0x097Fu) ||
        (cp >= 0x0E00u && cp <= 0x0E7Fu) || (cp >= 0x10A0u && cp <= 0x10FFu) ||
        (cp >= 0x1200u && cp <= 0x137Fu) || (cp >= 0x1780u && cp <= 0x17FFu) ||
        (cp >= 0x0E80u && cp <= 0x0EFFu)) {
        is_letter = true; is_token_cont = true;
        return 64u; // Other letter script
    }
    return 0;
}

std::string script_mask_name(uint32_t mask) {
    static const char * names[] = {"latin", "cyrillic", "greek", "arabic",
                                   "hebrew", "cjk", "other"};
    std::string out;
    for (uint32_t b = 0; b < 7; ++b) {
        if (mask & (1u << b)) {
            if (!out.empty()) out += "+";
            out += names[b];
        }
    }
    return out;
}

void detect_mixed_script(std::string_view field,
                         const char * field_name,
                         std::vector<ThreatMarker> & markers) {
    size_t i = 0;
    size_t token_start = 0;
    uint32_t mask = 0;
    uint32_t letters = 0;
    auto flush = [&]() {
        if (mask != 0 && (mask & (mask - 1u)) != 0u && letters >= 2) {
            ThreatMarker m;
            m.field = field_name;
            m.kind = "mixed-script";
            m.signature = script_mask_name(mask);
            m.offset = token_start;
            markers.push_back(m);
        }
        mask = 0;
        letters = 0;
    };
    while (i < field.size()) {
        uint32_t cp = 0;
        size_t consumed = decode_utf8(field, i, cp);
        bool is_letter = false;
        bool cont = false;
        uint32_t bit = script_bit(cp, is_letter, cont);
        if (!cont) {
            flush();
            i += consumed;
            continue;
        }
        if (mask == 0 && letters == 0) token_start = i;
        mask |= bit;
        if (is_letter) ++letters;
        i += consumed;
    }
    flush();
}

void scan_injection_field(std::string_view field,
                          const char * field_name,
                          std::vector<ThreatMarker> & markers) {
    std::string lower = to_lower_ascii(field);
    for (const InjectionPattern & p : kInjectionPatterns) {
        std::string_view needle(p.pattern);
        size_t pos = 0;
        int emitted = 0;
        while (pos < lower.size() && emitted < 8) {
            size_t hit = lower.find(needle, pos);
            if (hit == std::string::npos) break;
            ThreatMarker m;
            m.field = field_name;
            m.kind = "prompt-injection";
            m.signature = p.label;
            m.offset = hit;
            markers.push_back(m);
            ++emitted;
            pos = hit + needle.size();
        }
    }
}

} // namespace

QuarantineReport detect_untrusted(std::string_view title, std::string_view text) {
    QuarantineReport report;
    scan_injection_field(title, "title", report.markers);
    scan_injection_field(text, "text", report.markers);
    detect_mixed_script(title, "title", report.markers);
    detect_mixed_script(text, "text", report.markers);
    std::sort(report.markers.begin(), report.markers.end(),
              [](const ThreatMarker & a, const ThreatMarker & b) {
                  if (a.field != b.field) return a.field < b.field;
                  if (a.offset != b.offset) return a.offset < b.offset;
                  if (a.kind != b.kind) return a.kind < b.kind;
                  return a.signature < b.signature;
              });
    report.markers.erase(
        std::unique(report.markers.begin(), report.markers.end(),
                    [](const ThreatMarker & a, const ThreatMarker & b) {
                        return a.field == b.field && a.kind == b.kind &&
                               a.signature == b.signature && a.offset == b.offset;
                    }),
        report.markers.end());
    for (const ThreatMarker & m : report.markers) {
        if (std::find(report.reasons.begin(), report.reasons.end(), m.kind) ==
            report.reasons.end()) {
            report.reasons.push_back(m.kind);
        }
    }
    std::sort(report.reasons.begin(), report.reasons.end());
    report.quarantined = !report.markers.empty();
    return report;
}

// -----------------------------------------------------------------------------
// Chunking
// -----------------------------------------------------------------------------

namespace {

bool has_non_space(std::string_view text, size_t from) {
    for (size_t i = from; i < text.size(); ++i) {
        if (!is_ascii_space(static_cast<unsigned char>(text[i]))) return true;
    }
    return false;
}

size_t align_back_utf8(std::string_view text, size_t pos, size_t floor) {
    while (pos > floor && pos < text.size() &&
           is_cont_byte(static_cast<unsigned char>(text[pos]))) {
        --pos;
    }
    return pos;
}

size_t align_forward_utf8(std::string_view text, size_t pos) {
    while (pos < text.size() &&
           is_cont_byte(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    return pos;
}

} // namespace

ChunkSet chunk_text(std::string_view text, const ChunkConfig & config) {
    ChunkSet out;
    if (config.target_bytes == 0 || config.max_bytes == 0 ||
        config.target_bytes > config.max_bytes ||
        config.overlap_bytes >= config.target_bytes || config.max_chunks == 0) {
        out.status = "RED:chunk-config-invalid";
        return out;
    }
    if (text.empty()) {
        out.status = "NODATA:empty-text";
        return out;
    }
    const size_t n = text.size();
    size_t cursor = 0;
    while (cursor < n) {
        while (cursor < n && is_ascii_space(static_cast<unsigned char>(text[cursor]))) {
            ++cursor;
        }
        if (cursor >= n) break;
        if (out.chunks.size() >= config.max_chunks) {
            out.truncated = has_non_space(text, cursor);
            break;
        }
        size_t start = cursor;
        size_t tentative = start + config.target_bytes;
        if (tentative < start || tentative > n) tentative = n;
        size_t cut = tentative;
        if (tentative < n) {
            size_t floor = start + config.target_bytes / 2;
            if (floor < start) floor = start;
            bool broke = false;
            for (size_t j = tentative; j > floor; --j) {
                if (is_ascii_space(static_cast<unsigned char>(text[j - 1]))) {
                    cut = j - 1;
                    broke = true;
                    break;
                }
            }
            if (!broke && tentative < n) {
                // No natural boundary: split at the hard cap on a UTF-8 boundary.
                cut = tentative;
            }
        }
        cut = align_back_utf8(text, cut, start);
        while (cut > start &&
               is_ascii_space(static_cast<unsigned char>(text[cut - 1]))) {
            --cut;
        }
        if (cut <= start) {
            size_t p = align_forward_utf8(text, tentative);
            if (p <= start) p = start + 1;
            if (p > n) p = n;
            cut = p;
            while (cut > start &&
                   is_ascii_space(static_cast<unsigned char>(text[cut - 1]))) {
                --cut;
            }
            if (cut <= start) cut = p;
        }
        Chunk chunk;
        chunk.index = static_cast<uint32_t>(out.chunks.size());
        chunk.start = start;
        chunk.end = cut;
        chunk.text = std::string(text.substr(start, cut - start));
        chunk.span_sha256 = sha256_hex(chunk.text);
        out.chunks.push_back(std::move(chunk));
        if (cut >= n) break;
        size_t next = cut;
        if (config.overlap_bytes > 0) {
            next = cut > config.overlap_bytes ? cut - config.overlap_bytes : 0;
            next = align_forward_utf8(text, next);
            if (next <= start) next = cut;
        }
        cursor = next;
    }
    if (out.chunks.empty()) {
        out.status = "NODATA:empty-text";
        return out;
    }
    out.status = "OK";
    return out;
}

// -----------------------------------------------------------------------------
// Quote extraction
// -----------------------------------------------------------------------------

namespace {

std::vector<std::string> word_tokens(std::string_view s) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : s) {
        unsigned char c = static_cast<unsigned char>(ch);
        if (is_ascii_alnum(c)) {
            cur.push_back(lower_ascii(ch));
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

struct ByteSpan {
    size_t start;
    size_t end;
};

void append_sentence_spans(std::string_view text,
                           size_t min_bytes,
                           size_t max_bytes,
                           std::vector<ByteSpan> & spans) {
    const size_t n = text.size();
    size_t i = 0;
    auto emit_trimmed = [&](size_t s, size_t e) {
        while (s < e && is_ascii_space(static_cast<unsigned char>(text[s]))) ++s;
        while (e > s && is_ascii_space(static_cast<unsigned char>(text[e - 1]))) --e;
        if (e <= s) return;
        if (e - s <= max_bytes) {
            if (e - s >= min_bytes) spans.push_back(ByteSpan{s, e});
            return;
        }
        size_t cursor = s;
        while (cursor < e) {
            while (cursor < e &&
                   is_ascii_space(static_cast<unsigned char>(text[cursor]))) {
                ++cursor;
            }
            if (cursor >= e) break;
            size_t tentative = cursor + max_bytes;
            if (tentative < cursor || tentative > e) tentative = e;
            size_t cut = align_back_utf8(text, tentative, cursor);
            if (cut <= cursor) cut = align_forward_utf8(text, tentative);
            if (cut > e) cut = e;
            if (cut < e) {
                size_t floor = cursor + max_bytes / 2;
                for (size_t j = cut; j > floor; --j) {
                    if (is_ascii_space(static_cast<unsigned char>(text[j - 1]))) {
                        cut = j - 1;
                        break;
                    }
                }
            }
            while (cut > cursor &&
                   is_ascii_space(static_cast<unsigned char>(text[cut - 1]))) {
                --cut;
            }
            if (cut > cursor && cut - cursor >= min_bytes) {
                spans.push_back(ByteSpan{cursor, cut});
            }
            cursor = cut > cursor ? cut : cursor + 1;
            while (cursor < e &&
                   is_ascii_space(static_cast<unsigned char>(text[cursor]))) {
                ++cursor;
            }
        }
    };
    while (i < n) {
        size_t start = i;
        while (i < n) {
            char c = text[i];
            bool is_end = false;
            if (c == '\n') {
                is_end = true;
                ++i;
            } else if (c == '!' || c == '?') {
                is_end = true;
                ++i;
            } else if (c == '.') {
                char next = i + 1 < n ? text[i + 1] : '\0';
                if (i + 1 >= n || next == ' ' || next == '\t' || next == '\n' ||
                    next == '\r' || next == '"' || next == '\'' || next == ')' ||
                    next == ']') {
                    is_end = true;
                    ++i;
                } else {
                    ++i;
                }
            } else {
                ++i;
            }
            if (is_end) {
                while (i < n && (text[i] == '"' || text[i] == '\'' ||
                                 text[i] == ')' || text[i] == ']')) {
                    ++i;
                }
                break;
            }
        }
        emit_trimmed(start, i);
    }
}

} // namespace

QuoteSet extract_quotes(std::string_view text,
                        const std::vector<std::string> & query_terms,
                        const ChunkSet & chunks,
                        std::string_view source_key,
                        std::string_view canonical_url,
                        const QuoteConfig & config) {
    QuoteSet out;
    if (config.max_quote_bytes == 0 || config.min_quote_bytes == 0 ||
        config.min_quote_bytes > config.max_quote_bytes) {
        out.status = "RED:quote-config-invalid";
        return out;
    }
    if (text.empty()) {
        out.status = "NODATA:empty-text";
        return out;
    }
    if (config.max_quotes == 0) {
        out.status = "NODATA:no-quote-match";
        return out;
    }
    std::vector<ByteSpan> spans;
    append_sentence_spans(text, config.min_quote_bytes, config.max_quote_bytes, spans);

    std::vector<std::string> terms;
    for (const std::string & raw : query_terms) {
        for (const std::string & t : word_tokens(raw)) terms.push_back(t);
    }
    std::sort(terms.begin(), terms.end());
    terms.erase(std::unique(terms.begin(), terms.end()), terms.end());

    struct Scored {
        ByteSpan span;
        size_t score;
    };
    std::vector<Scored> scored;
    for (const ByteSpan & span : spans) {
        std::string_view piece = text.substr(span.start, span.end - span.start);
        size_t score = 0;
        if (!terms.empty()) {
            for (const std::string & w : word_tokens(piece)) {
                if (std::binary_search(terms.begin(), terms.end(), w)) ++score;
            }
            if (score == 0) continue;
        }
        scored.push_back(Scored{span, score});
    }
    if (scored.empty()) {
        out.status = "NODATA:no-quote-match";
        return out;
    }
    std::sort(scored.begin(), scored.end(), [](const Scored & a, const Scored & b) {
        if (a.score != b.score) return a.score > b.score;
        return a.span.start < b.span.start;
    });
    if (scored.size() > config.max_quotes) scored.resize(config.max_quotes);
    std::sort(scored.begin(), scored.end(), [](const Scored & a, const Scored & b) {
        return a.span.start < b.span.start;
    });

    for (const Scored & sc : scored) {
        Quote q;
        q.start = sc.span.start;
        q.end = sc.span.end;
        q.text = std::string(text.substr(q.start, q.end - q.start));
        q.span_sha256 = sha256_hex(q.text);
        q.chunk_index = -1;
        for (const Chunk & c : chunks.chunks) {
            if (c.start <= q.start && q.end <= c.end) {
                q.chunk_index = static_cast<int64_t>(c.index);
                break;
            }
        }
        if (q.chunk_index < 0) {
            for (const Chunk & c : chunks.chunks) {
                if (q.start >= c.start && q.start < c.end) {
                    q.chunk_index = static_cast<int64_t>(c.index);
                    break;
                }
            }
        }
        q.citation = "[" + std::string(source_key) + " | " +
                     std::string(canonical_url) + "#" +
                     std::to_string(q.start) + "-" + std::to_string(q.end) +
                     " | sha256:" + q.span_sha256 + "]";
        out.quotes.push_back(std::move(q));
    }
    out.status = "OK";
    return out;
}

bool validate_quote_span(std::string_view text, const Quote & quote) {
    if (quote.start > quote.end || quote.end > text.size()) return false;
    if (quote.end - quote.start != quote.text.size()) return false;
    std::string_view slice = text.substr(quote.start, quote.end - quote.start);
    if (slice != quote.text) return false;
    return sha256_hex(slice) == quote.span_sha256;
}

// -----------------------------------------------------------------------------
// Source keys, dedup, cache hints
// -----------------------------------------------------------------------------

std::string source_key_for(std::string_view canonical_url) {
    if (canonical_url.empty()) return std::string();
    return "web:v1:" + sha256_hex(canonical_url);
}

std::vector<DedupVerdict> dedup_sources(const std::vector<DedupInput> & inputs) {
    std::vector<DedupVerdict> out;
    out.reserve(inputs.size());
    std::vector<std::pair<std::string, size_t>> seen_source;
    std::vector<std::pair<std::string, size_t>> seen_content;
    for (size_t i = 0; i < inputs.size(); ++i) {
        DedupVerdict v;
        v.input_index = i;
        v.accepted = false;
        if (inputs[i].canonical_url.empty()) {
            v.reason = "invalid-url";
            out.push_back(std::move(v));
            continue;
        }
        v.source_key = source_key_for(inputs[i].canonical_url);
        if (inputs[i].content_sha256.empty()) {
            v.reason = "missing-content-sha256";
            out.push_back(std::move(v));
            continue;
        }
        bool dup = false;
        for (const auto & entry : seen_source) {
            if (entry.first == v.source_key) {
                v.reason = "duplicate-source";
                v.duplicate_of = entry.second;
                dup = true;
                break;
            }
        }
        if (!dup) {
            for (const auto & entry : seen_content) {
                if (entry.first == inputs[i].content_sha256) {
                    v.reason = "duplicate-content";
                    v.duplicate_of = entry.second;
                    dup = true;
                    break;
                }
            }
        }
        if (dup) {
            out.push_back(std::move(v));
            continue;
        }
        v.accepted = true;
        v.reason = "ok";
        seen_source.emplace_back(v.source_key, i);
        seen_content.emplace_back(inputs[i].content_sha256, i);
        out.push_back(std::move(v));
    }
    return out;
}

CacheHints compute_cache_hints(std::string_view source_key,
                               std::string_view text_sha256,
                               const ChunkSet & chunks,
                               uint64_t fetched_at_ms,
                               uint64_t ttl_ms,
                               uint64_t now_ms,
                               bool content_eligible) {
    CacheHints h;
    h.fetched_at_ms = fetched_at_ms;
    h.ttl_ms = ttl_ms;
    h.fresh_until_ms = sat_add_u64(fetched_at_ms, ttl_ms);
    h.stale = (now_ms < fetched_at_ms) || (now_ms > h.fresh_until_ms);
    h.cache_key = "webcache:v1:" + std::string(source_key);
    std::string first_chunk = chunks.chunks.empty()
                                  ? std::string()
                                  : chunks.chunks[0].span_sha256;
    h.prefix_key = "webprefix:v1:" +
                   sha256_hex(std::string(source_key) + "|" +
                              std::string(text_sha256) + "|" + first_chunk);
    size_t prefix_bytes = chunks.chunks.empty() ? 0 : chunks.chunks[0].end;
    if (prefix_bytes > std::numeric_limits<uint32_t>::max()) {
        h.stable_prefix_bytes = std::numeric_limits<uint32_t>::max();
    } else {
        h.stable_prefix_bytes = static_cast<uint32_t>(prefix_bytes);
    }
    h.prefix_reuse_eligible =
        content_eligible && !h.stale && !source_key.empty() && !chunks.chunks.empty();
    return h;
}

// -----------------------------------------------------------------------------
// Canonical JSON receipt
// -----------------------------------------------------------------------------

std::string json_escape(std::string_view raw) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(raw.size() + 2);
    out.push_back('"');
    for (char ch : raw) {
        unsigned char c = static_cast<unsigned char>(ch);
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
                    out.push_back(hex[(c >> 4) & 0x0f]);
                    out.push_back(hex[c & 0x0f]);
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

namespace {

void append_json_bool(std::string & out, bool v) {
    out += v ? "true" : "false";
}

void append_json_u64(std::string & out, uint64_t v) {
    out += std::to_string(v);
}

} // namespace

std::string build_receipt_json(const WebDocument & doc) {
    std::string o;
    o.reserve(1024);
    o.push_back('{');
    o += "\"cache_key\":" + json_escape(doc.cache.cache_key);
    o += ",\"canonical_url\":" + json_escape(doc.canonical_url);
    o += ",\"chunks\":[";
    for (size_t i = 0; i < doc.chunk_set.chunks.size(); ++i) {
        const Chunk & c = doc.chunk_set.chunks[i];
        if (i) o.push_back(',');
        o.push_back('{');
        o += "\"end\":" + std::to_string(static_cast<uint64_t>(c.end));
        o += ",\"index\":" + std::to_string(c.index);
        o += ",\"span_sha256\":" + json_escape(c.span_sha256);
        o += ",\"start\":" + std::to_string(static_cast<uint64_t>(c.start));
        o.push_back('}');
    }
    o += "],\"citations\":[";
    for (size_t i = 0; i < doc.quote_set.quotes.size(); ++i) {
        const Quote & q = doc.quote_set.quotes[i];
        if (i) o.push_back(',');
        o.push_back('{');
        o += "\"chunk_index\":" + std::to_string(q.chunk_index);
        o += ",\"citation\":" + json_escape(q.citation);
        o += ",\"end\":" + std::to_string(static_cast<uint64_t>(q.end));
        o += ",\"quote\":" + json_escape(q.text);
        o += ",\"span_sha256\":" + json_escape(q.span_sha256);
        o += ",\"start\":" + std::to_string(static_cast<uint64_t>(q.start));
        o.push_back('}');
    }
    o += "],\"content_type\":" + json_escape(doc.content_type);
    o += ",\"export_allowed\":";
    append_json_bool(o, doc.export_allowed);
    o += ",\"fetched_at_ms\":";
    append_json_u64(o, doc.fetched_at_ms);
    o += ",\"fresh_until_ms\":";
    append_json_u64(o, doc.cache.fresh_until_ms);
    o += ",\"html_sha256\":" + json_escape(doc.html_sha256);
    o += ",\"prefix_key\":" + json_escape(doc.cache.prefix_key);
    o += ",\"prefix_reuse_eligible\":";
    append_json_bool(o, doc.cache.prefix_reuse_eligible);
    o += ",\"quarantine_reasons\":[";
    for (size_t i = 0; i < doc.quarantine_reasons.size(); ++i) {
        if (i) o.push_back(',');
        o += json_escape(doc.quarantine_reasons[i]);
    }
    o += "],\"quarantined\":";
    append_json_bool(o, doc.quarantined);
    o += ",\"redaction_count\":" +
         std::to_string(static_cast<uint64_t>(doc.redaction_count));
    o += ",\"redactions\":[";
    for (size_t i = 0; i < doc.redactions.size(); ++i) {
        const Redaction & r = doc.redactions[i];
        if (i) o.push_back(',');
        o.push_back('{');
        o += "\"end\":" + std::to_string(static_cast<uint64_t>(r.end));
        o += ",\"field\":" + json_escape(r.field);
        o += ",\"kind\":" + json_escape(r.kind);
        o += ",\"start\":" + std::to_string(static_cast<uint64_t>(r.start));
        o.push_back('}');
    }
    o += "],\"source_key\":" + json_escape(doc.source_key);
    o += ",\"stable_prefix_bytes\":";
    append_json_u64(o, doc.cache.stable_prefix_bytes);
    o += ",\"stale\":";
    append_json_bool(o, doc.cache.stale);
    o += ",\"status\":" + json_escape(doc.status);
    o += ",\"text_sha256\":" + json_escape(doc.text_sha256);
    o += ",\"threat_markers\":[";
    for (size_t i = 0; i < doc.threat_markers.size(); ++i) {
        const ThreatMarker & m = doc.threat_markers[i];
        if (i) o.push_back(',');
        o.push_back('{');
        o += "\"field\":" + json_escape(m.field);
        o += ",\"kind\":" + json_escape(m.kind);
        o += ",\"offset\":" + std::to_string(static_cast<uint64_t>(m.offset));
        o += ",\"signature\":" + json_escape(m.signature);
        o.push_back('}');
    }
    o += "],\"title\":" + json_escape(doc.title);
    o += ",\"title_sha256\":" + json_escape(doc.title_sha256);
    o += ",\"truncated\":";
    append_json_bool(o, doc.truncated);
    o += ",\"ttl_ms\":";
    append_json_u64(o, doc.ttl_ms);
    o += ",\"untrusted\":";
    append_json_bool(o, doc.untrusted);
    o.push_back('}');
    return o;
}

// -----------------------------------------------------------------------------
// Pipeline
// -----------------------------------------------------------------------------

namespace {

void finalize_document(WebDocument & doc) {
    doc.receipt_json = build_receipt_json(doc);
    doc.receipt_sha256 = sha256_hex(doc.receipt_json);
}

WebDocument fail_with(WebDocument & doc, const std::string & status) {
    doc.status = status;
    doc.export_allowed = false;
    finalize_document(doc);
    return doc;
}

std::string join_reasons(const std::vector<std::string> & reasons) {
    std::string out;
    for (size_t i = 0; i < reasons.size(); ++i) {
        if (i) out.push_back('+');
        out += reasons[i];
    }
    if (out.empty()) out = "marker";
    return out;
}

} // namespace

WebDocument ingest_response(std::string_view requested_url,
                            const ProviderResponse & response,
                            const WebEvidenceConfig & config,
                            const SiteRuleSet & rules,
                            std::string_view user_agent) {
    WebDocument doc;
    doc.requested_url.assign(requested_url.data(), requested_url.size());
    doc.untrusted = true;
    doc.fetched_at_ms = response.fetched_at_ms != 0
                            ? response.fetched_at_ms
                            : config.now_ms;
    doc.ttl_ms = config.ttl_ms;

    UrlParts url = canonicalize_url(requested_url);
    if (!url.valid) return fail_with(doc, url.error);
    doc.canonical_url = url.canonical;
    doc.source_key = source_key_for(url.canonical);

    EgressDecision eg = check_egress(url, config.egress);
    if (!eg.allowed) return fail_with(doc, eg.status);

    AccessDecision access = check_access(url, rules, user_agent);
    if (!access.allowed) return fail_with(doc, access.status);

    UrlParts active = url;
    if (!response.final_url.empty()) {
        UrlParts final_parts = canonicalize_url(response.final_url);
        if (!final_parts.valid) {
            return fail_with(doc, "RED:egress-redirect-blocked");
        }
        EgressDecision fe = check_egress(final_parts, config.egress);
        if (!fe.allowed) {
            return fail_with(doc, "RED:egress-redirect-blocked");
        }
        AccessDecision fa = check_access(final_parts, rules, user_agent);
        if (!fa.allowed) {
            return fail_with(doc, "RED:egress-redirect-blocked");
        }
        active = final_parts;
        access = fa;
        doc.canonical_url = active.canonical;
        doc.source_key = source_key_for(active.canonical);
    }

    std::string guard_status = evaluate_provider_guards(response, config.guards);
    if (guard_status != "OK") return fail_with(doc, guard_status);

    ExtractionResult ex = extract_content(response.body, response.content_type,
                                          config.extract);
    if (!ex.ok) return fail_with(doc, ex.status);
    doc.content_type = normalize_content_type(response.content_type);
    doc.truncated = ex.truncated_text || ex.truncated_title;
    doc.html_sha256 = sha256_hex(response.body);

    RedactionResult rt = redact_field(ex.title, "title");
    RedactionResult rb = redact_field(ex.text, "text");
    doc.title = rt.text;
    doc.text = rb.text;
    doc.redactions = rt.redactions;
    doc.redactions.insert(doc.redactions.end(), rb.redactions.begin(), rb.redactions.end());
    std::sort(doc.redactions.begin(), doc.redactions.end(),
              [](const Redaction & a, const Redaction & b) {
                  if (a.field != b.field) return a.field < b.field;
                  if (a.start != b.start) return a.start < b.start;
                  if (a.end != b.end) return a.end < b.end;
                  return a.kind < b.kind;
              });
    doc.redaction_count = doc.redactions.size();
    if (doc.text.empty()) return fail_with(doc, "NODATA:empty-extracted-text");
    doc.title_sha256 = sha256_hex(doc.title);
    doc.text_sha256 = sha256_hex(doc.text);

    QuarantineReport qr = detect_untrusted(doc.title, doc.text);
    doc.quarantined = qr.quarantined;
    doc.threat_markers = qr.markers;
    doc.quarantine_reasons = qr.reasons;

    ChunkSet cs = chunk_text(doc.text, config.chunk);
    if (cs.status != "OK") return fail_with(doc, cs.status);
    doc.chunk_set = cs;
    doc.truncated = doc.truncated || cs.truncated;

    bool content_eligible = !doc.quarantined && access.export_allowed;
    doc.cache = compute_cache_hints(doc.source_key, doc.text_sha256, doc.chunk_set,
                                    doc.fetched_at_ms, config.ttl_ms,
                                    config.now_ms, content_eligible);

    if (config.now_ms < doc.fetched_at_ms) {
        return fail_with(doc, "RED:clock-skew");
    }
    if (doc.cache.stale) {
        doc.export_allowed = false;
        if (config.reject_stale) return fail_with(doc, "NODATA:stale");
    }
    if (doc.quarantined) {
        doc.export_allowed = false;
        doc.quote_set.status = "NODATA:quarantined";
        return fail_with(doc, "NODATA:quarantined:" +
                                   join_reasons(doc.quarantine_reasons));
    }

    QuoteSet qs = extract_quotes(doc.text, config.query_terms, doc.chunk_set,
                                 doc.source_key, doc.canonical_url, config.quote);
    doc.quote_set = qs;
    if (qs.status != "OK") {
        doc.export_allowed = false;
        return fail_with(doc, qs.status);
    }
    doc.export_allowed = access.export_allowed && !doc.cache.stale;
    if (!doc.export_allowed) {
        // ResearchOnly: local quotes are available, export/citation is denied.
        doc.cache.prefix_reuse_eligible = false;
    }
    doc.status = "OK";
    finalize_document(doc);
    return doc;
}

WebDocument fetch_offline(std::string_view requested_url,
                          const OfflineProviderFn & provider,
                          const WebEvidenceConfig & config,
                          const SiteRuleSet & rules,
                          std::string_view user_agent) {
    UrlParts url = canonicalize_url(requested_url);
    if (!url.valid) {
        ProviderResponse empty;
        return ingest_response(requested_url, empty, config, rules, user_agent);
    }
    EgressDecision eg = check_egress(url, config.egress);
    if (!eg.allowed) {
        ProviderResponse empty;
        return ingest_response(requested_url, empty, config, rules, user_agent);
    }
    AccessDecision access = check_access(url, rules, user_agent);
    if (!access.allowed) {
        ProviderResponse empty;
        return ingest_response(requested_url, empty, config, rules, user_agent);
    }
    if (!provider) {
        WebDocument doc;
        doc.requested_url.assign(requested_url.data(), requested_url.size());
        doc.canonical_url = url.canonical;
        doc.source_key = source_key_for(url.canonical);
        doc.fetched_at_ms = config.now_ms;
        doc.ttl_ms = config.ttl_ms;
        return fail_with(doc, "NODATA:provider-missing");
    }
    ProviderResponse response;
    try {
        response = provider(url.canonical, config.guards.timeout_ms);
    } catch (...) {
        WebDocument doc;
        doc.requested_url.assign(requested_url.data(), requested_url.size());
        doc.canonical_url = url.canonical;
        doc.source_key = source_key_for(url.canonical);
        doc.fetched_at_ms = config.now_ms;
        doc.ttl_ms = config.ttl_ms;
        return fail_with(doc, "RED:provider-exception");
    }
    return ingest_response(requested_url, response, config, rules, user_agent);
}

// -----------------------------------------------------------------------------
// Integrity verification
// -----------------------------------------------------------------------------

IntegrityReport verify_integrity(const WebDocument & doc) {
    IntegrityReport out;
    bool has_content = !doc.text.empty() || !doc.chunk_set.chunks.empty() ||
                       doc.status == "OK";
    if (!has_content) {
        out.status = is_typed_status(doc.status) ? doc.status : "NODATA:no-content";
        out.reason = "no-content-to-verify";
        return out;
    }
    if (doc.text_sha256 != sha256_hex(doc.text)) {
        out.status = "RED:tamper-text";
        out.reason = "text-sha256-mismatch";
        return out;
    }
    if (doc.title_sha256 != sha256_hex(doc.title)) {
        out.status = "RED:tamper-title";
        out.reason = "title-sha256-mismatch";
        return out;
    }
    if (!doc.text.empty() && doc.chunk_set.chunks.empty()) {
        out.status = "RED:tamper-chunk";
        out.reason = "chunks-missing";
        return out;
    }
    for (size_t i = 0; i < doc.chunk_set.chunks.size(); ++i) {
        const Chunk & c = doc.chunk_set.chunks[i];
        if (c.index != i || c.start > c.end || c.end > doc.text.size()) {
            out.status = "RED:tamper-chunk";
            out.reason = "chunk-bounds";
            return out;
        }
        std::string_view slice = std::string_view(doc.text).substr(c.start, c.end - c.start);
        if (slice != c.text || sha256_hex(slice) != c.span_sha256) {
            out.status = "RED:tamper-chunk";
            out.reason = "chunk-sha256-mismatch";
            return out;
        }
    }
    for (const Quote & q : doc.quote_set.quotes) {
        if (!validate_quote_span(doc.text, q)) {
            out.status = "RED:tamper-quote";
            out.reason = "quote-span-mismatch";
            return out;
        }
    }
    if (!doc.receipt_json.empty() || !doc.receipt_sha256.empty()) {
        if (sha256_hex(doc.receipt_json) != doc.receipt_sha256) {
            out.status = "RED:tamper-receipt";
            out.reason = "receipt-sha256-mismatch";
            return out;
        }
        if (build_receipt_json(doc) != doc.receipt_json) {
            out.status = "RED:tamper-receipt";
            out.reason = "receipt-not-canonical";
            return out;
        }
    }
    out.ok = true;
    out.status = "OK";
    out.reason = "ok";
    return out;
}

} // namespace web_evidence
} // namespace cyber_llama
