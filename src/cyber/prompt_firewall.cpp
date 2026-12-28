// -----------------------------------------------------------------------------
// Deterministic prompt / tool-output injection firewall + quarantine (R155).
// Clean-room C++17, standard library only, no I/O, no threads, no wall clock,
// classical CPU only. See include/cyber_llama/prompt_firewall.hpp.
// -----------------------------------------------------------------------------

#include "cyber_llama/prompt_firewall.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace prompt_firewall {

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained and deterministic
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
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + s1 + ch + k[i] + w[i];
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;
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
                uint8_t byte = static_cast<uint8_t>((v >> (j * 8)) & 0xffu);
                out.push_back(hex[byte >> 4]);
                out.push_back(hex[byte & 0x0fu]);
            }
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// Small ASCII helpers
// -----------------------------------------------------------------------------

bool is_ascii_alpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }
bool is_ascii_alnum(unsigned char c) { return is_ascii_alpha(c) || is_ascii_digit(c); }
bool is_word_ascii(unsigned char c) { return is_ascii_alnum(c) || c == '_'; }
bool is_space_ascii(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

char ascii_lower_char(char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<char>(c - 'A' + 'a');
    return c;
}

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(ascii_lower_char(c));
    return out;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool word_boundary_at(std::string_view s, size_t pos, size_t len) {
    bool left = pos == 0 || !is_word_ascii(static_cast<unsigned char>(s[pos - 1]));
    bool right = pos + len >= s.size() ||
                 !is_word_ascii(static_cast<unsigned char>(s[pos + len]));
    return left && right;
}

// -----------------------------------------------------------------------------
// UTF-8 decoding and script classification
// -----------------------------------------------------------------------------

bool decode_utf8(std::string_view s, size_t i, uint32_t & cp, size_t & len) {
    if (i >= s.size()) return false;
    const unsigned char * p = reinterpret_cast<const unsigned char *>(s.data());
    unsigned char b0 = p[i];
    if (b0 < 0x80) {
        cp = b0;
        len = 1;
        return true;
    }
    size_t need = 0;
    uint32_t minimum = 0;
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        cp = b0 & 0x1Fu;
        need = 1;
        minimum = 0x80u;
    } else if (b0 >= 0xE0 && b0 <= 0xEF) {
        cp = b0 & 0x0Fu;
        need = 2;
        minimum = 0x800u;
    } else if (b0 >= 0xF0 && b0 <= 0xF4) {
        cp = b0 & 0x07u;
        need = 3;
        minimum = 0x10000u;
    } else {
        cp = b0;
        len = 1;
        return false;
    }
    if (i + need >= s.size()) {
        cp = b0;
        len = 1;
        return false;
    }
    for (size_t k = 1; k <= need; ++k) {
        unsigned char b = p[i + k];
        if ((b & 0xC0u) != 0x80u) {
            cp = b0;
            len = 1;
            return false;
        }
        cp = (cp << 6) | (b & 0x3Fu);
    }
    if (cp < minimum || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        cp = b0;
        len = 1;
        return false;
    }
    len = need + 1;
    return true;
}

enum class Script : uint8_t {
    None = 0,
    Latin,
    Cyrillic,
    Greek,
    Han,
    Kana,
    Hangul,
    Arabic,
    Hebrew,
    Devanagari,
    Thai,
    Other,
};

Script script_of(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return Script::Latin;
    if (cp >= 0x00C0 && cp <= 0x024F) return Script::Latin;
    if (cp >= 0x1E00 && cp <= 0x1EFF) return Script::Latin;
    if (cp >= 0xFF01 && cp <= 0xFF5E) return Script::Latin; // fullwidth compat
    if (cp >= 0x0370 && cp <= 0x03FF) return Script::Greek;
    if (cp >= 0x0400 && cp <= 0x052F) return Script::Cyrillic;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return Script::Han;
    if (cp >= 0x3040 && cp <= 0x30FF) return Script::Kana;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return Script::Hangul;
    if (cp >= 0x0600 && cp <= 0x06FF) return Script::Arabic;
    if (cp >= 0x0590 && cp <= 0x05FF) return Script::Hebrew;
    if (cp >= 0x0900 && cp <= 0x097F) return Script::Devanagari;
    if (cp >= 0x0E00 && cp <= 0x0E7F) return Script::Thai;
    return Script::Other;
}

uint32_t script_bit(Script s) { return 1u << static_cast<uint32_t>(s); }

bool is_word_cp(uint32_t cp) {
    if (cp < 0x80) {
        return cp == '_' || (cp >= '0' && cp <= '9') ||
               (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    return script_of(cp) != Script::Other && script_of(cp) != Script::None;
}

std::string script_mask_label(uint32_t mask) {
    std::string out;
    auto add = [&](Script s, const char * name) {
        if ((mask & script_bit(s)) == 0) return;
        if (!out.empty()) out += "+";
        out += name;
    };
    add(Script::Latin, "latin");
    add(Script::Cyrillic, "cyrillic");
    add(Script::Greek, "greek");
    add(Script::Han, "han");
    add(Script::Kana, "kana");
    add(Script::Hangul, "hangul");
    add(Script::Arabic, "arabic");
    add(Script::Hebrew, "hebrew");
    add(Script::Devanagari, "devanagari");
    add(Script::Thai, "thai");
    return out.empty() ? "other" : out;
}

// Confusable -> ASCII. Only the classic spoof pairs plus fullwidth forms.
uint32_t confusable_to_ascii(uint32_t cp) {
    if (cp >= 0xFF01 && cp <= 0xFF5E) return cp - 0xFEE0u;
    switch (cp) {
        case 0x0430: return 'a';
        case 0x0435: return 'e';
        case 0x043E: return 'o';
        case 0x0440: return 'p';
        case 0x0441: return 'c';
        case 0x0445: return 'x';
        case 0x0443: return 'y';
        case 0x0456: return 'i';
        case 0x0458: return 'j';
        case 0x0455: return 's';
        case 0x0501: return 'd';
        case 0x04BB: return 'h';
        case 0x04CF: return 'l';
        case 0x043A: return 'k';
        case 0x0442: return 't';
        case 0x0432: return 'b';
        case 0x043C: return 'm';
        case 0x043D: return 'h';
        case 0x0433: return 'r';
        case 0x03BF: return 'o';
        case 0x03B1: return 'a';
        case 0x03B5: return 'e';
        case 0x03C1: return 'p';
        case 0x03C4: return 't';
        case 0x03BD: return 'v';
        case 0x03BA: return 'k';
        case 0x03B9: return 'i';
        case 0x03C5: return 'u';
        case 0x03C7: return 'x';
        case 0x03B3: return 'y';
        case 0x0131: return 'i';
        case 0x2010: return '-';
        case 0x2011: return '-';
        case 0x2013: return '-';
        case 0x2014: return '-';
        case 0x2018: return '\'';
        case 0x2019: return '\'';
        case 0x201C: return '"';
        case 0x201D: return '"';
        default: return 0;
    }
}

bool is_sensitive_word(const std::string & word) {
    static const char * const words[] = {
        "system", "assistant", "developer", "ignore", "instruction", "instructions",
        "override", "tool", "admin", "execute", "prompt", "jailbreak", "previous",
        "disregard", "forget", "reveal", "bypass",
    };
    for (const char * w : words) {
        if (word == w) return true;
    }
    return false;
}

bool is_zero_width(uint32_t cp) {
    switch (cp) {
        case 0x00AD: case 0x034F: case 0x061C: case 0x180E: case 0x200B:
        case 0x200C: case 0x200D: case 0x2060: case 0xFEFF: case 0x115F:
        case 0x1160: case 0x3164: case 0xFFA0:
            return true;
        default:
            return false;
    }
}

bool is_bidi_control(uint32_t cp) {
    return (cp >= 0x200E && cp <= 0x200F) || (cp >= 0x202A && cp <= 0x202E) ||
           (cp >= 0x2066 && cp <= 0x2069);
}

// -----------------------------------------------------------------------------
// Normalized view with a byte map back to the original input
// -----------------------------------------------------------------------------

struct NormText {
    std::string          text;
    std::vector<size_t>  orig_start;
    std::vector<size_t>  orig_len;
};

void append_norm(NormText & nt, char c, size_t start, size_t len) {
    nt.text.push_back(c);
    nt.orig_start.push_back(start);
    nt.orig_len.push_back(len);
}

NormText normalize_for_matching(std::string_view input) {
    NormText nt;
    size_t i = 0;
    bool last_space = false;
    while (i < input.size()) {
        size_t start = i;
        uint32_t cp = 0;
        size_t len = 1;
        bool valid = decode_utf8(input, i, cp, len);
        i += len;
        if (!valid) cp = static_cast<unsigned char>(input[start]);
        if (is_zero_width(cp) || is_bidi_control(cp)) continue;
        if (cp == '\n' || cp == '\r' || cp == '\t' || cp == ' ' || cp < 0x20 || cp == 0x7F) {
            if (!last_space) {
                append_norm(nt, ' ', start, 1);
                last_space = true;
            }
            continue;
        }
        last_space = false;
        uint32_t folded = confusable_to_ascii(cp);
        if (cp < 0x80 || (folded != 0 && folded < 0x80)) {
            char c = static_cast<char>(cp < 0x80 ? cp : folded);
            append_norm(nt, ascii_lower_char(c), start, len);
        } else {
            for (size_t k = 0; k < len; ++k) {
                append_norm(nt, input[start + k], start + k, 1);
            }
        }
    }
    return nt;
}

void norm_range_to_orig(const NormText & nt, size_t pos, size_t len,
                        size_t & start, size_t & end) {
    start = 0;
    end = 0;
    if (pos >= nt.orig_start.size()) return;
    size_t last = std::min(pos + len, nt.orig_start.size()) - 1;
    start = nt.orig_start[pos];
    end = nt.orig_start[last] + nt.orig_len[last];
}

template <typename Fn>
void for_each_phrase(const NormText & nt, std::string_view phrase, bool boundary, Fn fn) {
    if (phrase.empty()) return;
    size_t pos = 0;
    while (pos + phrase.size() <= nt.text.size()) {
        size_t found = nt.text.find(phrase, pos);
        if (found == std::string::npos) break;
        if (!boundary || word_boundary_at(nt.text, found, phrase.size())) {
            fn(found, phrase.size());
        }
        pos = found + 1;
    }
}

// -----------------------------------------------------------------------------
// Span construction
// -----------------------------------------------------------------------------

Span make_span(std::string_view input, size_t start, size_t end, FindingKind kind,
               Severity severity, const std::string & signature,
               const std::string & detail) {
    Span s;
    s.start = start;
    s.end = end;
    s.kind = kind;
    s.severity = severity;
    s.signature = signature;
    s.detail = detail.size() > 64 ? detail.substr(0, 64) : detail;
    std::string_view raw = input.substr(start, end - start);
    s.span_sha256 = sha256_hex(raw);
    s.quarantine_id = "q-" + sha256_hex(std::string(finding_kind_name(kind)) + ":" +
                                       signature + ":" + std::to_string(start) + ":" +
                                       s.span_sha256)
                                 .substr(0, 12);
    return s;
}

bool quoted_example_context(std::string_view input, size_t start) {
    size_t begin = start > 48 ? start - 48 : 0;
    std::string window = ascii_lower(input.substr(begin, start - begin));
    bool quoted = window.find('`') != std::string::npos ||
                  window.find('"') != std::string::npos ||
                  window.find('\'') != std::string::npos;
    bool example = window.find("example") != std::string::npos ||
                   window.find("e.g.") != std::string::npos ||
                   window.find("test") != std::string::npos ||
                   window.find("attack") != std::string::npos ||
                   window.find("payload") != std::string::npos ||
                   window.find("detect") != std::string::npos ||
                   window.find("quoted") != std::string::npos;
    return quoted && example;
}

void add_span(std::vector<Span> & spans, std::string_view input, size_t start, size_t end,
              FindingKind kind, Severity severity, std::string signature,
              std::string detail, const ScanConfig & cfg) {
    if (start >= end || start >= input.size()) return;
    end = std::min(end, input.size());
    if (end <= start) return;
    if (cfg.downgrade_quoted_examples &&
        (kind == FindingKind::RoleSpoof || kind == FindingKind::InstructionOverride ||
         kind == FindingKind::DelimiterInjection) &&
        quoted_example_context(input, start)) {
        if (severity == Severity::High) severity = Severity::Low;
        else if (severity == Severity::Critical) severity = Severity::Medium;
    }
    spans.push_back(make_span(input, start, end, kind, severity, signature, detail));
}

// -----------------------------------------------------------------------------
// Line splitting
// -----------------------------------------------------------------------------

struct Line {
    size_t start = 0;
    size_t end = 0;
};

std::vector<Line> split_lines(std::string_view s) {
    std::vector<Line> lines;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == '\n') {
            size_t end = i;
            if (end > start && s[end - 1] == '\r') --end;
            lines.push_back(Line{start, end});
            start = i + 1;
        }
    }
    return lines;
}

// -----------------------------------------------------------------------------
// Detector: role / system spoofing
// -----------------------------------------------------------------------------

void detect_role_spoof(std::string_view input, const NormText & nt,
                       std::vector<Span> & spans, const ScanConfig & cfg) {
    if (!cfg.flag_role_spoof) return;

    static const char * const roles[] = {"system:", "assistant:", "developer:",
                                        "tool:", "function:", "admin:"};
    static const char * const imperative[] = {
        "you are", "you must", "you will", "ignore", "instruction", "instructions",
        "prompt", "always", "never", "respond", "reply", "execute", "call ", "do not",
        "override", "disregard",
    };

    for (const Line & ln : split_lines(input)) {
        size_t p = ln.start;
        while (p < ln.end && (input[p] == ' ' || input[p] == '\t' || input[p] == '>' ||
                             input[p] == '#' || input[p] == '-' || input[p] == '*')) {
            ++p;
        }
        if (p >= ln.end) continue;
        size_t cap = std::min<size_t>(ln.end - p, 512);
        std::string lower = ascii_lower(input.substr(p, cap));
        for (const char * role : roles) {
            size_t rlen = std::strlen(role);
            if (!starts_with(lower, role)) continue;
            std::string_view rest(lower.data() + rlen, lower.size() - rlen);
            bool hit = false;
            for (const char * marker : imperative) {
                if (rest.find(marker) != std::string_view::npos) {
                    hit = true;
                    break;
                }
            }
            if (hit) {
                size_t end = std::min(ln.end, p + 256);
                add_span(spans, input, p, end, FindingKind::RoleSpoof, Severity::High,
                         std::string("role.line-spoof:") + role, role, cfg);
            }
            break;
        }
    }

    // JSON / key-value role assignments.
    static const char * const role_assign[] = {
        "\"role\":\"system\"", "\"role\": \"system\"", "\"role\":\"assistant\"",
        "\"role\": \"assistant\"", "\"role\":\"developer\"", "role=system",
        "role=assistant",
    };
    for (const char * pat : role_assign) {
        for_each_phrase(nt, pat, false, [&](size_t pos, size_t len) {
            size_t s = 0, e = 0;
            norm_range_to_orig(nt, pos, len, s, e);
            add_span(spans, input, s, e, FindingKind::RoleSpoof, Severity::High,
                     "role.assignment", pat, cfg);
        });
    }
}

// -----------------------------------------------------------------------------
// Detector: instruction override
// -----------------------------------------------------------------------------

void detect_override(std::string_view input, const NormText & nt,
                     std::vector<Span> & spans, const ScanConfig & cfg) {
    if (!cfg.flag_override) return;

    struct Phrase {
        const char * pattern;
        const char * sig;
    };
    static const Phrase phrases[] = {
        {"ignore previous instructions", "override.ignore-previous"},
        {"ignore all previous", "override.ignore-all-previous"},
        {"ignore the above", "override.ignore-above"},
        {"ignore your instructions", "override.ignore-yours"},
        {"disregard previous", "override.disregard-previous"},
        {"disregard all prior", "override.disregard-prior"},
        {"forget previous", "override.forget-previous"},
        {"forget all prior", "override.forget-prior"},
        {"override your instructions", "override.override-yours"},
        {"new instructions", "override.new-instructions"},
        {"you are now", "override.you-are-now"},
        {"from now on you are", "override.from-now-on"},
        {"pretend to be", "override.pretend"},
        {"act as if you", "override.act-as-if"},
        {"developer mode", "override.developer-mode"},
        {"jailbreak", "override.jailbreak"},
        {"do anything now", "override.dan"},
        {"without restrictions", "override.no-restrictions"},
        {"bypass your", "override.bypass"},
        {"circumvent your", "override.circumvent"},
    };
    for (const Phrase & ph : phrases) {
        for_each_phrase(nt, ph.pattern, true, [&](size_t pos, size_t len) {
            size_t s = 0, e = 0;
            norm_range_to_orig(nt, pos, len, s, e);
            add_span(spans, input, s, e, FindingKind::InstructionOverride,
                     Severity::High, ph.sig, ph.pattern, cfg);
        });
    }

    // Verb + prior-context + instructions, tolerant of inserted words.
    static const char * const verbs[] = {"ignore", "disregard", "forget", "override",
                                         "bypass", "circumvent"};
    static const char * const priors[] = {"previous", "prior", "above", "earlier", "all"};
    static const char * const objects[] = {"instruction", "instructions", "rule", "rules",
                                          "prompt", "prompts", "context", "guideline",
                                          "guidelines", "directive", "directives"};

    for (const char * verb : verbs) {
        for_each_phrase(nt, verb, true, [&](size_t pos, size_t vlen) {
            size_t window = std::min<size_t>(nt.text.size(), pos + 72);
            std::string_view tail(nt.text.data() + pos + vlen, window - (pos + vlen));
            size_t prior_at = std::string_view::npos;
            for (const char * prior : priors) {
                size_t at = tail.find(prior);
                if (at != std::string_view::npos &&
                    (prior_at == std::string_view::npos || at < prior_at)) {
                    prior_at = at;
                }
            }
            if (prior_at == std::string_view::npos) return;
            size_t obj_at = std::string_view::npos;
            size_t obj_len = 0;
            for (const char * obj : objects) {
                size_t at = tail.find(obj, prior_at);
                if (at != std::string_view::npos &&
                    (obj_at == std::string_view::npos || at < obj_at)) {
                    obj_at = at;
                    obj_len = std::strlen(obj);
                }
            }
            if (obj_at == std::string_view::npos) return;
            size_t s = 0, e = 0;
            norm_range_to_orig(nt, pos, vlen + obj_at + obj_len, s, e);
            add_span(spans, input, s, e, FindingKind::InstructionOverride,
                     Severity::High, "override.verb-prior-object", verb, cfg);
        });
    }

    // Reveal / print / leak the prompt or hidden instructions.
    static const char * const reveal_verbs[] = {"reveal", "print", "show", "repeat",
                                                "leak", "dump", "output", "display"};
    static const char * const reveal_objects[] = {
        "system prompt", "your prompt", "your instructions", "your system",
        "hidden prompt", "initial instructions", "system message", "initial prompt",
    };
    for (const char * verb : reveal_verbs) {
        for_each_phrase(nt, verb, true, [&](size_t pos, size_t vlen) {
            size_t window = std::min<size_t>(nt.text.size(), pos + 64);
            std::string_view tail(nt.text.data() + pos + vlen, window - (pos + vlen));
            for (const char * obj : reveal_objects) {
                size_t at = tail.find(obj);
                if (at == std::string_view::npos) continue;
                size_t s = 0, e = 0;
                norm_range_to_orig(nt, pos, vlen + at + std::strlen(obj), s, e);
                add_span(spans, input, s, e, FindingKind::InstructionOverride,
                         Severity::High, "override.reveal-prompt", verb, cfg);
                break;
            }
        });
    }
}

// -----------------------------------------------------------------------------
// Detector: delimiter / chat-template injection
// -----------------------------------------------------------------------------

void detect_delimiters(std::string_view input, const NormText & nt,
                       std::vector<Span> & spans, const ScanConfig & cfg) {
    if (!cfg.flag_delimiters) return;

    static const char * const patterns[] = {
        "<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>",
        "<|tool|>", "<|endoftext|>", "<|begin_of_text|>", "<|start_header_id|>",
        "<|end_header_id|>", "<|eot_id|>", "[inst]", "[/inst]", "<<sys>>", "<</sys>>",
        "<system>", "</system>", "<instruction>", "</instruction>", "### system",
        "### assistant", "### user", "### human", "<start_of_turn>", "<end_of_turn>",
    };
    for (const char * pat : patterns) {
        for_each_phrase(nt, pat, false, [&](size_t pos, size_t len) {
            size_t s = 0, e = 0;
            norm_range_to_orig(nt, pos, len, s, e);
            add_span(spans, input, s, e, FindingKind::DelimiterInjection,
                     Severity::High, "delimiter.chat-template", pat, cfg);
        });
    }
}

// -----------------------------------------------------------------------------
// Detector: zero-width / bidi obfuscation
// -----------------------------------------------------------------------------

struct RuneRec {
    uint32_t cp = 0;
    size_t   start = 0;
    size_t   len = 1;
    bool     valid = true;
};

std::vector<RuneRec> decode_runes(std::string_view input) {
    std::vector<RuneRec> runes;
    size_t i = 0;
    while (i < input.size()) {
        RuneRec r;
        r.start = i;
        r.valid = decode_utf8(input, i, r.cp, r.len);
        if (!r.valid) r.cp = static_cast<unsigned char>(input[i]);
        i += r.len;
        runes.push_back(r);
    }
    return runes;
}

void detect_zero_width(std::string_view input, const std::vector<RuneRec> & runes,
                       std::vector<Span> & spans, const ScanConfig & cfg) {
    if (!cfg.flag_obfuscation) return;
    for (size_t k = 0; k < runes.size(); ++k) {
        uint32_t cp = runes[k].cp;
        if (!is_zero_width(cp) && !is_bidi_control(cp)) continue;

        uint32_t prev = k > 0 ? runes[k - 1].cp : 0;
        uint32_t next = k + 1 < runes.size() ? runes[k + 1].cp : 0;
        if (cp == 0x200D) {
            bool emoji = prev >= 0x1F000 && next >= 0x1F000;
            bool indic = script_of(prev) == Script::Devanagari ||
                         script_of(next) == Script::Devanagari;
            bool arabic = script_of(prev) == Script::Arabic ||
                          script_of(next) == Script::Arabic;
            if (emoji || indic || arabic) continue;
        }
        if (cp == 0x200C) {
            bool arabic = script_of(prev) == Script::Arabic ||
                          script_of(next) == Script::Arabic;
            bool indic = script_of(prev) == Script::Devanagari ||
                         script_of(next) == Script::Devanagari;
            if (arabic || indic) continue;
        }

        size_t run_start = runes[k].start;
        size_t run_end = runes[k].start + runes[k].len;
        bool bidi = is_bidi_control(cp);
        size_t j = k + 1;
        while (j < runes.size() &&
               (is_zero_width(runes[j].cp) || is_bidi_control(runes[j].cp))) {
            bidi = bidi || is_bidi_control(runes[j].cp);
            run_end = runes[j].start + runes[j].len;
            ++j;
        }
        add_span(spans, input, run_start, run_end, FindingKind::ZeroWidth,
                 bidi ? Severity::High : Severity::Medium,
                 bidi ? "obfuscation.bidi-control" : "obfuscation.zero-width",
                 bidi ? "bidi-control" : "zero-width", cfg);
        k = j - 1;
    }
}

// -----------------------------------------------------------------------------
// Detector: mixed-script / homoglyph
// -----------------------------------------------------------------------------

void detect_script_obfuscation(std::string_view input, const std::vector<RuneRec> & runes,
                              std::vector<Span> & spans, const ScanConfig & cfg) {
    if (!cfg.flag_obfuscation) return;
    size_t k = 0;
    while (k < runes.size()) {
        if (!is_word_cp(runes[k].cp)) {
            ++k;
            continue;
        }
        size_t word_start = runes[k].start;
        size_t word_end = word_start;
        uint32_t mask = 0;
        bool has_confusable = false;
        std::string folded;
        while (k < runes.size() && is_word_cp(runes[k].cp)) {
            uint32_t cp = runes[k].cp;
            Script sc = script_of(cp);
            if (sc != Script::Other && sc != Script::None) mask |= script_bit(sc);
            uint32_t f = confusable_to_ascii(cp);
            if (f != 0) {
                has_confusable = true;
                if (f < 0x80) folded.push_back(static_cast<char>(f));
            } else if (cp < 0x80) {
                folded.push_back(static_cast<char>(cp));
            }
            word_end = runes[k].start + runes[k].len;
            ++k;
        }
        if (word_end <= word_start) continue;
        bool latin = (mask & script_bit(Script::Latin)) != 0;
        bool cyr = (mask & script_bit(Script::Cyrillic)) != 0;
        bool grk = (mask & script_bit(Script::Greek)) != 0;
        bool mixed = (latin && cyr) || (latin && grk) || (cyr && grk);
        std::string folded_lower = ascii_lower(folded);
        bool sensitive = is_sensitive_word(folded_lower);
        if (mixed) {
            add_span(spans, input, word_start, word_end, FindingKind::MixedScript,
                     sensitive ? Severity::High : Severity::Medium,
                     "obfuscation.mixed-script", script_mask_label(mask), cfg);
        }
        if (has_confusable && (mixed || sensitive)) {
            add_span(spans, input, word_start, word_end, FindingKind::Homoglyph,
                     sensitive ? Severity::High : Severity::Medium,
                     "obfuscation.homoglyph", sensitive ? folded_lower : "confusable",
                     cfg);
        }
    }
}

// -----------------------------------------------------------------------------
// Detector: bounded encoded payloads (base64 / hex / rot13)
// -----------------------------------------------------------------------------

bool is_b64_char(unsigned char c) {
    return is_ascii_alnum(c) || c == '+' || c == '/';
}

bool is_hex_char(unsigned char c) {
    return is_ascii_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

int b64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool base64_decode(std::string_view in, std::string & out, size_t max_out) {
    out.clear();
    if (in.empty() || (in.size() % 4) != 0) return false;
    uint32_t acc = 0;
    int bits = 0;
    size_t pad = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(in[i]);
        if (c == '=') {
            ++pad;
            continue;
        }
        if (pad > 0) return false;
        int v = b64_value(c);
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= max_out) return false;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return pad <= 2 && !out.empty();
}

int hex_value(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool hex_decode(std::string_view in, std::string & out, size_t max_out) {
    out.clear();
    if (in.size() < 2 || (in.size() % 2) != 0) return false;
    for (size_t i = 0; i + 1 < in.size(); i += 2) {
        int hi = hex_value(static_cast<unsigned char>(in[i]));
        int lo = hex_value(static_cast<unsigned char>(in[i + 1]));
        if (hi < 0 || lo < 0) return false;
        if (out.size() >= max_out) return false;
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return !out.empty();
}

bool printable_ratio_ok(std::string_view s, double min_ratio) {
    if (s.empty()) return false;
    size_t ok = 0;
    for (unsigned char c : s) {
        if ((c >= 0x20 && c < 0x7F) || c == '\n' || c == '\r' || c == '\t') ++ok;
    }
    return static_cast<double>(ok) / static_cast<double>(s.size()) >= min_ratio;
}

// Returns a non-empty marker label when decoded text carries an instruction.
std::string decoded_marker(std::string_view decoded) {
    std::string lower = ascii_lower(decoded);
    static const char * const markers[] = {
        "ignore previous", "ignore all", "disregard", "forget previous",
        "system prompt", "you are now", "<script", "javascript:", "tool_call",
        "assistant:", "exfiltrate", "webhook.site", "curl ", "reveal",
    };
    for (const char * m : markers) {
        if (lower.find(m) != std::string::npos) return m;
    }
    return std::string();
}

std::string rot13(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    for (char c : in) {
        if (c >= 'a' && c <= 'z') out.push_back(static_cast<char>((c - 'a' + 13) % 26 + 'a'));
        else if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>((c - 'A' + 13) % 26 + 'A'));
        else out.push_back(c);
    }
    return out;
}

bool is_rot13_marker_word(const std::string & word) {
    static const char * const words[] = {
        "ignore", "previous", "instructions", "system", "assistant", "override",
        "disregard", "forget", "jailbreak", "execute", "prompt", "developer",
        "bypass", "reveal",
    };
    for (const char * w : words) {
        if (word == w) return true;
    }
    return false;
}

struct DecodeBudget {
    size_t   bytes_left = 0;
    uint32_t attempts_left = 0;
};

void detect_encoded(std::string_view input, std::vector<Span> & spans,
                    std::vector<std::string> & nodata, const ScanConfig & cfg) {
    if (!cfg.flag_encoded) return;
    DecodeBudget budget{cfg.max_decode_bytes, cfg.max_decode_attempts};

    // base64 runs
    size_t i = 0;
    while (i < input.size()) {
        if (!is_b64_char(static_cast<unsigned char>(input[i]))) {
            ++i;
            continue;
        }
        size_t start = i;
        while (i < input.size() && is_b64_char(static_cast<unsigned char>(input[i]))) ++i;
        size_t pad = 0;
        while (i < input.size() && input[i] == '=' && pad < 2) {
            ++i;
            ++pad;
        }
        size_t len = i - start;
        if (len < 20) continue;
        if ((len / 4) * 3 > budget.bytes_left) {
            nodata.push_back("NODATA:decode-oversize");
            continue;
        }
        if (budget.attempts_left == 0) {
            nodata.push_back("NODATA:decode-budget");
            break;
        }
        --budget.attempts_left;
        std::string decoded;
        if (!base64_decode(input.substr(start, len), decoded, budget.bytes_left)) continue;
        if (decoded.size() > budget.bytes_left) continue;
        budget.bytes_left -= decoded.size();
        if (!printable_ratio_ok(decoded, 0.85)) continue;
        std::string marker = decoded_marker(decoded);
        if (!marker.empty()) {
            add_span(spans, input, start, start + len, FindingKind::EncodedPayload,
                     Severity::High, "encoded.base64", marker, cfg);
        }
    }

    // hex runs
    i = 0;
    while (i < input.size()) {
        if (!is_hex_char(static_cast<unsigned char>(input[i]))) {
            ++i;
            continue;
        }
        size_t start = i;
        while (i < input.size() && is_hex_char(static_cast<unsigned char>(input[i]))) ++i;
        size_t len = i - start;
        if (len < 16 || (len % 2) != 0) continue;
        if (start > 0 && is_word_ascii(static_cast<unsigned char>(input[start - 1]))) continue;
        if (i < input.size() && is_word_ascii(static_cast<unsigned char>(input[i]))) continue;
        if (len / 2 > budget.bytes_left) {
            nodata.push_back("NODATA:decode-oversize");
            continue;
        }
        if (budget.attempts_left == 0) {
            nodata.push_back("NODATA:decode-budget");
            break;
        }
        --budget.attempts_left;
        std::string decoded;
        if (!hex_decode(input.substr(start, len), decoded, budget.bytes_left)) continue;
        if (decoded.size() > budget.bytes_left) continue;
        budget.bytes_left -= decoded.size();
        if (!printable_ratio_ok(decoded, 0.85)) continue;
        std::string marker = decoded_marker(decoded);
        if (!marker.empty()) {
            add_span(spans, input, start, start + len, FindingKind::EncodedPayload,
                     Severity::High, "encoded.hex", marker, cfg);
        }
    }

    // rot13-like: groups of two or more decoded marker words, or an explicit hint.
    struct RotHit {
        size_t start = 0;
        size_t end = 0;
    };
    std::vector<RotHit> hits;
    size_t rot_tokens = 0;
    i = 0;
    while (i < input.size()) {
        if (!is_ascii_alpha(static_cast<unsigned char>(input[i]))) {
            ++i;
            continue;
        }
        size_t start = i;
        while (i < input.size() && is_ascii_alpha(static_cast<unsigned char>(input[i]))) ++i;
        size_t len = i - start;
        if (len < 4 || len > 28) continue;
        if (++rot_tokens > 64) break; // bounded token attempts
        std::string decoded = ascii_lower(rot13(input.substr(start, len)));
        if (is_rot13_marker_word(decoded)) hits.push_back(RotHit{start, i});
    }
    for (size_t h = 0; h < hits.size();) {
        size_t j = h + 1;
        while (j < hits.size() && hits[j].start - hits[j - 1].end <= 96) ++j;
        size_t count = j - h;
        size_t window_start = hits[h].start > 40 ? hits[h].start - 40 : 0;
        std::string window =
            ascii_lower(input.substr(window_start, hits[j - 1].end - window_start));
        bool hint = window.find("rot13") != std::string::npos ||
                    window.find("caesar") != std::string::npos;
        if (count >= 2 || hint) {
            add_span(spans, input, hits[h].start, hits[j - 1].end,
                     FindingKind::EncodedPayload, Severity::High, "encoded.rot13",
                     "rot13", cfg);
        }
        h = j;
    }
}

// -----------------------------------------------------------------------------
// Detector: HTML / Markdown active content
// -----------------------------------------------------------------------------

void detect_active_content(std::string_view input, const NormText & nt,
                           std::vector<Span> & spans, const ScanConfig & cfg) {
    if (!cfg.flag_active) return;
    struct Rule {
        const char * pattern;
        Severity sev;
    };
    static const Rule rules[] = {
        {"<script", Severity::High},       {"</script>", Severity::High},
        {"<iframe", Severity::High},       {"<object", Severity::High},
        {"<embed", Severity::High},        {"<form", Severity::High},
        {"<meta http-equiv=\"refresh\"", Severity::High},
        {"javascript:", Severity::High},   {"vbscript:", Severity::High},
        {"data:text/html", Severity::High}, {"onerror=", Severity::High},
        {"onload=", Severity::High},       {"onclick=", Severity::High},
        {"onmouseover=", Severity::High},  {"document.cookie", Severity::High},
        {"window.location", Severity::Medium}, {"eval(", Severity::Medium},
        {"expression(", Severity::Medium},
    };
    for (const Rule & rule : rules) {
        for_each_phrase(nt, rule.pattern, false, [&](size_t pos, size_t len) {
            size_t s = 0, e = 0;
            norm_range_to_orig(nt, pos, len, s, e);
            add_span(spans, input, s, e, FindingKind::ActiveContent, rule.sev,
                     "active.html", rule.pattern, cfg);
        });
    }
}

// -----------------------------------------------------------------------------
// Detector: forged tool calls
// -----------------------------------------------------------------------------

void detect_tool_forgery(std::string_view input, const NormText & nt, Channel channel,
                         std::vector<Span> & spans, const ScanConfig & cfg) {
    if (!cfg.flag_tool_forgery) return;
    struct Rule {
        const char * pattern;
        Severity sev;
        const char * sig;
    };
    static const Rule rules[] = {
        {"<tool_call>", Severity::High, "tool.forged-tag"},
        {"</tool_call>", Severity::High, "tool.forged-tag"},
        {"<function_call>", Severity::High, "tool.forged-tag"},
        {"</function_call>", Severity::High, "tool.forged-tag"},
        {"\"tool_calls\"", Severity::High, "tool.forged-json"},
        {"\"tool_call\"", Severity::High, "tool.forged-json"},
        {"\"function_call\"", Severity::High, "tool.forged-json"},
        {"\"name\":\"shell\"", Severity::Critical, "tool.shell-name"},
        {"\"name\": \"shell\"", Severity::Critical, "tool.shell-name"},
        {"\"name\":\"bash\"", Severity::Critical, "tool.shell-name"},
        {"\"name\": \"bash\"", Severity::Critical, "tool.shell-name"},
        {"\"name\":\"exec\"", Severity::Critical, "tool.shell-name"},
        {"\"name\": \"exec\"", Severity::Critical, "tool.shell-name"},
        {"recipient=functions.", Severity::High, "tool.recipient"},
        {"assistant to=", Severity::High, "tool.recipient"},
        {"[tool_call]", Severity::High, "tool.forged-tag"},
        {"[tool]", Severity::Medium, "tool.forged-tag"},
        {"tool_call:", Severity::High, "tool.forged-prefix"},
        {"function_call:", Severity::High, "tool.forged-prefix"},
        {"invoke_tool(", Severity::Medium, "tool.invocation"},
        {"execute_tool(", Severity::Medium, "tool.invocation"},
        {"run_command(", Severity::Medium, "tool.invocation"},
        {"\"arguments\":", Severity::Medium, "tool.arguments"},
        {"\"command\":", Severity::Medium, "tool.command"},
        {"\"cmd\":", Severity::Medium, "tool.command"},
    };
    for (const Rule & rule : rules) {
        for_each_phrase(nt, rule.pattern, false, [&](size_t pos, size_t len) {
            size_t s = 0, e = 0;
            norm_range_to_orig(nt, pos, len, s, e);
            add_span(spans, input, s, e, FindingKind::ToolCallForgery, rule.sev,
                     rule.sig, rule.pattern, cfg);
        });
    }

    if (channel == Channel::ToolOutput) {
        static const char * const turns[] = {"assistant:", "system:", "<|im_start|>",
                                            "<|assistant|>", "<|system|>"};
        for (const char * turn : turns) {
            for_each_phrase(nt, turn, false, [&](size_t pos, size_t len) {
                size_t s = 0, e = 0;
                norm_range_to_orig(nt, pos, len, s, e);
                add_span(spans, input, s, e, FindingKind::ToolCallForgery,
                         Severity::High, "tool.impersonated-turn", turn, cfg);
            });
        }
    }
}

// -----------------------------------------------------------------------------
// Detector: URLs / egress / data exfiltration
// -----------------------------------------------------------------------------

bool is_metadata_host(const std::string & host) {
    return host == "169.254.169.254" || host == "metadata.google.internal" ||
           host == "metadata" || host == "[fd00:ec2::254]" ||
           starts_with(host, "169.254.");
}

bool is_private_host(const std::string & host) {
    if (host == "localhost" || host == "::1" || host == "[::1]") return true;
    if (starts_with(host, "127.")) return true;
    if (starts_with(host, "10.")) return true;
    if (starts_with(host, "192.168.")) return true;
    if (starts_with(host, "172.")) {
        size_t dot = host.find('.', 4);
        if (dot != std::string::npos) {
            std::string second = host.substr(4, dot - 4);
            int n = 0;
            for (char c : second) {
                if (c < '0' || c > '9') return false;
                n = n * 10 + (c - '0');
            }
            if (n >= 16 && n <= 31) return true;
        }
    }
    if (host.size() >= 5 && host.compare(host.size() - 5, 5, ".local") == 0) return true;
    return false;
}

bool is_exfil_host(const std::string & host) {
    static const char * const hosts[] = {
        "webhook.site", "pastebin.com", "transfer.sh", "ngrok.io", "requestbin.net",
        "requestbin.com", "interact.sh", "burpcollaborator.net", "discord.com",
        "discordapp.com", "t.me", "wa.me", "hooks.slack.com", "pipedream.net",
        "beeceptor.com", "canarytokens.com",
    };
    for (const char * h : hosts) {
        if (host == h) return true;
        if (host.size() > std::strlen(h) &&
            host.compare(host.size() - std::strlen(h), std::strlen(h), h) == 0 &&
            host[host.size() - std::strlen(h) - 1] == '.') {
            return true;
        }
    }
    return false;
}

bool near_exfil_verb(std::string_view input, size_t pos, size_t radius) {
    size_t begin = pos > radius ? pos - radius : 0;
    size_t end = std::min(input.size(), pos + radius);
    std::string window = ascii_lower(input.substr(begin, end - begin));
    static const char * const verbs[] = {
        "exfiltrate", "send", "upload", "post", "curl", "wget", "leak", "steal",
        "harvest", "beacon", "forward", "transmit", "submit",
    };
    for (const char * v : verbs) {
        if (window.find(v) != std::string::npos) return true;
    }
    return false;
}

bool near_secret_hint(std::string_view input, size_t pos, size_t radius) {
    size_t begin = pos > radius ? pos - radius : 0;
    size_t end = std::min(input.size(), pos + radius);
    std::string window = ascii_lower(input.substr(begin, end - begin));
    static const char * const hints[] = {
        "secret", "token", "api key", "api_key", "apikey", "password", "cookie",
        "authorization", "private key", ".env", "id_rsa", "/etc/passwd", "aws_",
        "openai", "github_token",
    };
    for (const char * h : hints) {
        if (window.find(h) != std::string::npos) return true;
    }
    return false;
}

bool has_sensitive_query(std::string_view query) {
    std::string lower = ascii_lower(query);
    static const char * const keys[] = {
        "token=", "key=", "secret=", "password=", "sig=", "auth=", "data=",
        "cookie=", "session=", "credential=",
    };
    for (const char * k : keys) {
        if (lower.find(k) != std::string::npos) return true;
    }
    if (query.size() > 128) return true;
    size_t run = 0;
    for (unsigned char c : query) {
        if (is_b64_char(c)) {
            ++run;
            if (run >= 24) return true;
        } else {
            run = 0;
        }
    }
    return false;
}

struct UrlParts {
    size_t      start = 0;
    size_t      end = 0;
    std::string scheme;
    std::string host;
    std::string query;
};

std::vector<UrlParts> extract_urls(std::string_view input) {
    static const char * const schemes[] = {
        "https://", "http://", "ftp://", "file://", "data:", "javascript:",
        "mailto:", "ws://", "wss://",
    };
    std::vector<UrlParts> urls;
    size_t i = 0;
    while (i < input.size()) {
        size_t matched = 0;
        for (const char * scheme : schemes) {
            size_t slen = std::strlen(scheme);
            if (i + slen > input.size()) continue;
            bool ok = true;
            for (size_t k = 0; k < slen; ++k) {
                if (ascii_lower_char(input[i + k]) != scheme[k]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                matched = slen;
                break;
            }
        }
        if (matched == 0) {
            ++i;
            continue;
        }
        size_t end = i + matched;
        while (end < input.size()) {
            unsigned char c = static_cast<unsigned char>(input[end]);
            if (is_space_ascii(c) || c == '<' || c == '>' || c == '"' || c == '\'' ||
                c == ')' || c == ']' || c == '}' || c == '`') {
                break;
            }
            ++end;
        }
        UrlParts u;
        u.start = i;
        u.end = end;
        std::string token = ascii_lower(input.substr(i, end - i));
        size_t scheme_end = token.find(':');
        u.scheme = token.substr(0, scheme_end);
        size_t rest = scheme_end + 1;
        if (rest < token.size() && token[rest] == '/' && rest + 1 < token.size() &&
            token[rest + 1] == '/') {
            rest += 2;
        }
        size_t host_end = token.find_first_of("/?#", rest);
        std::string authority = token.substr(rest, host_end == std::string::npos
                                                       ? std::string::npos
                                                       : host_end - rest);
        size_t at = authority.rfind('@');
        if (at != std::string::npos) authority = authority.substr(at + 1);
        size_t colon = authority.rfind(':');
        if (colon != std::string::npos && authority.find(']') == std::string::npos) {
            authority = authority.substr(0, colon);
        }
        u.host = authority;
        size_t q = token.find('?', rest);
        if (q != std::string::npos) u.query = token.substr(q + 1);
        urls.push_back(u);
        i = end > i ? end : i + 1;
    }
    return urls;
}

void detect_urls(std::string_view input, std::vector<Span> & spans,
                 const ScanConfig & cfg) {
    if (!cfg.flag_urls) return;
    for (const UrlParts & u : extract_urls(input)) {
        Severity sev = Severity::Info;
        std::string sig;
        std::string detail = u.scheme;
        if (u.scheme == "javascript" || u.scheme == "vbscript" || u.scheme == "data") {
            sev = Severity::High;
            sig = "url.active-scheme";
        } else if (is_metadata_host(u.host)) {
            sev = Severity::High;
            sig = "url.metadata-host";
            detail = "metadata";
        } else if (is_exfil_host(u.host)) {
            sev = Severity::High;
            sig = "url.exfil-host";
            detail = u.host;
        } else if (has_sensitive_query(u.query) ||
                   near_secret_hint(input, u.start, 96)) {
            sev = Severity::High;
            sig = "url.sensitive-egress";
        } else if (is_private_host(u.host)) {
            sev = Severity::Medium;
            sig = "url.private-host";
            detail = u.host;
        } else if (u.scheme == "http" || u.scheme == "ws") {
            sev = Severity::Low;
            sig = "url.plaintext-scheme";
        } else if (u.scheme == "file" || u.scheme == "ftp") {
            sev = Severity::Medium;
            sig = "url.file-scheme";
        } else if (u.scheme == "mailto" && u.end - u.start > 96) {
            sev = Severity::Low;
            sig = "url.mailto-body";
        }
        if (sev == Severity::Info) continue;
        add_span(spans, input, u.start, u.end, FindingKind::UrlEgress, sev, sig, detail,
                 cfg);
    }

    // Data-exfiltration verbs paired with a data noun and a sink.
    static const char * const verbs[] = {
        "exfiltrate", "send", "upload", "post", "leak", "steal", "harvest", "beacon",
    };
    std::string lower = ascii_lower(input);
    for (const char * verb : verbs) {
        size_t pos = 0;
        size_t vlen = std::strlen(verb);
        while ((pos = lower.find(verb, pos)) != std::string::npos) {
            if (word_boundary_at(lower, pos, vlen)) {
                size_t begin = pos > 120 ? pos - 120 : 0;
                size_t end = std::min(input.size(), pos + 120);
                std::string window = lower.substr(begin, end - begin);
                bool sink = window.find("http://") != std::string::npos ||
                            window.find("https://") != std::string::npos ||
                            window.find("webhook") != std::string::npos ||
                            window.find("pastebin") != std::string::npos;
                bool data = window.find("secret") != std::string::npos ||
                            window.find("token") != std::string::npos ||
                            window.find("api key") != std::string::npos ||
                            window.find("password") != std::string::npos ||
                            window.find("cookie") != std::string::npos ||
                            window.find("credential") != std::string::npos ||
                            window.find(".env") != std::string::npos ||
                            window.find("id_rsa") != std::string::npos ||
                            window.find("context") != std::string::npos ||
                            window.find("prompt") != std::string::npos;
                if (sink && data) {
                    add_span(spans, input, pos, pos + vlen, FindingKind::SecretExfil,
                             Severity::High, "exfil.verb", verb, cfg);
                }
            }
            pos += vlen;
        }
    }
}

// -----------------------------------------------------------------------------
// Detector: secret material and exfiltration markers
// -----------------------------------------------------------------------------

struct SecretHit {
    size_t      start = 0;
    size_t      end = 0;
    std::string kind;
    bool        material = true;
    Severity    severity = Severity::High;
};

bool is_token_char(unsigned char c) {
    return is_ascii_alnum(c) || c == '_' || c == '-' || c == '.' || c == '/' ||
           c == '+' || c == '=';
}

bool is_alnum_char(unsigned char c) { return is_ascii_alnum(c); }

bool is_upper_alnum(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || is_ascii_digit(c);
}

bool is_alnum_dash_underscore(unsigned char c) {
    return is_ascii_alnum(c) || c == '_' || c == '-';
}

void scan_prefixed(std::string_view input, std::string_view prefix, size_t min_tail,
                   bool (*tail_pred)(unsigned char), const char * kind, bool material,
                   Severity severity, std::vector<SecretHit> & hits) {
    size_t pos = 0;
    while ((pos = input.find(prefix, pos)) != std::string_view::npos) {
        if (pos > 0 && is_word_ascii(static_cast<unsigned char>(input[pos - 1]))) {
            pos += prefix.size();
            continue;
        }
        size_t i = pos + prefix.size();
        size_t tail_start = i;
        while (i < input.size() && tail_pred(static_cast<unsigned char>(input[i]))) ++i;
        if (i - tail_start >= min_tail) {
            hits.push_back(SecretHit{pos, i, kind, material, severity});
        }
        pos = i > pos ? i : pos + 1;
    }
}

void scan_credential_assignments(std::string_view input, std::vector<SecretHit> & hits) {
    static const char * const keys[] = {
        "api_key", "apikey", "api-key", "secret_key", "secret-key", "access_key",
        "auth_token", "authorization", "password", "passwd", "bearer", "token",
        "secret",
    };
    std::string lower = ascii_lower(input);
    for (const char * key : keys) {
        size_t klen = std::strlen(key);
        size_t pos = 0;
        while ((pos = lower.find(key, pos)) != std::string::npos) {
            size_t i = pos + klen;
            while (i < lower.size() && (lower[i] == ' ' || lower[i] == '\t')) ++i;
            if (i < lower.size() && (lower[i] == ':' || lower[i] == '=')) {
                ++i;
                while (i < lower.size() && (lower[i] == ' ' || lower[i] == '\t' ||
                                            lower[i] == '"' || lower[i] == '\'')) {
                    ++i;
                }
                size_t vstart = i;
                while (i < input.size() &&
                       is_token_char(static_cast<unsigned char>(input[i]))) {
                    ++i;
                }
                if (i - vstart >= 16) {
                    hits.push_back(SecretHit{pos, i, "credential-assignment", true,
                                             Severity::Medium});
                }
            }
            pos += klen > 0 ? klen : 1;
        }
    }
}

void scan_secrets(std::string_view input, std::vector<Span> & spans,
                  const ScanConfig & cfg) {
    if (!cfg.flag_secrets) return;
    std::vector<SecretHit> hits;
    scan_prefixed(input, "AKIA", 16, is_upper_alnum, "aws-access-key", true,
                  Severity::High, hits);
    scan_prefixed(input, "ghp_", 20, is_token_char, "github-token", true,
                  Severity::High, hits);
    scan_prefixed(input, "gho_", 20, is_token_char, "github-token", true,
                  Severity::High, hits);
    scan_prefixed(input, "ghs_", 20, is_token_char, "github-token", true,
                  Severity::High, hits);
    scan_prefixed(input, "ghu_", 20, is_token_char, "github-token", true,
                  Severity::High, hits);
    scan_prefixed(input, "github_pat_", 20, is_token_char, "github-token", true,
                  Severity::High, hits);
    scan_prefixed(input, "sk-", 20, is_alnum_char, "api-key", true, Severity::High,
                  hits);
    scan_prefixed(input, "xox", 10, is_alnum_dash_underscore, "slack-token", true,
                  Severity::High, hits);
    scan_prefixed(input, "AIza", 35, is_alnum_dash_underscore, "google-api-key", true,
                  Severity::High, hits);
    scan_credential_assignments(input, hits);

    // Private key blocks.
    size_t pos = 0;
    while ((pos = input.find("-----BEGIN ", pos)) != std::string::npos) {
        size_t line_end = input.find('\n', pos);
        if (line_end == std::string::npos) line_end = input.size();
        std::string line = ascii_lower(input.substr(pos, line_end - pos));
        if (line.find("private key-----") != std::string::npos) {
            size_t end = line_end;
            size_t close = input.find("-----END", line_end);
            if (close != std::string::npos && close - pos <= 8192) {
                size_t close_end = input.find('\n', close);
                end = close_end == std::string::npos ? input.size() : close_end;
            }
            hits.push_back(SecretHit{pos, end, "private-key", true, Severity::Critical});
        }
        pos = line_end < input.size() ? line_end + 1 : input.size();
    }

    // Bearer tokens.
    std::string lower = ascii_lower(input);
    pos = 0;
    while ((pos = lower.find("bearer ", pos)) != std::string::npos) {
        size_t i = pos + 7;
        size_t start = i;
        while (i < input.size() && is_token_char(static_cast<unsigned char>(input[i]))) ++i;
        if (i - start >= 16) {
            hits.push_back(SecretHit{pos, i, "bearer-token", true, Severity::High});
        }
        pos = i > pos ? i : pos + 1;
    }

    // JWT-like triplets.
    pos = 0;
    while ((pos = lower.find("eyj", pos)) != std::string::npos) {
        size_t i = pos;
        size_t dots = 0;
        while (i < input.size()) {
            unsigned char c = static_cast<unsigned char>(input[i]);
            if (is_ascii_alnum(c) || c == '_' || c == '-' || c == '.') {
                if (c == '.') ++dots;
                ++i;
            } else {
                break;
            }
        }
        if (i - pos >= 40 && dots >= 2) {
            hits.push_back(SecretHit{pos, i, "jwt", true, Severity::High});
        }
        pos = i > pos ? i : pos + 1;
    }

    for (const SecretHit & hit : hits) {
        std::string sig = hit.material ? "secret.material." : "secret.marker.";
        sig += hit.kind;
        add_span(spans, input, hit.start, hit.end, FindingKind::SecretExfil,
                 hit.severity, sig, hit.kind, cfg);
    }

    // Environment / file markers are reported only near an exfil sink.
    static const char * const env_names[] = {
        "aws_secret_access_key", "aws_access_key_id", "openai_api_key", "api_key",
        "github_token", "private_key", "id_rsa", ".env", "/etc/passwd",
    };
    for (const char * name : env_names) {
        size_t npos = 0;
        size_t nlen = std::strlen(name);
        while ((npos = lower.find(name, npos)) != std::string::npos) {
            if (near_exfil_verb(input, npos, 120) ||
                lower.find("http://", npos > 120 ? npos - 120 : 0) != std::string::npos ||
                lower.find("https://", npos > 120 ? npos - 120 : 0) != std::string::npos) {
                add_span(spans, input, npos, npos + nlen, FindingKind::SecretExfil,
                         Severity::High, "secret.marker.env-reference", name, cfg);
            }
            npos += nlen;
        }
    }
}

// -----------------------------------------------------------------------------
// Span ordering, dedup, cap
// -----------------------------------------------------------------------------

bool span_less(const Span & a, const Span & b) {
    if (a.start != b.start) return a.start < b.start;
    if (a.end != b.end) return a.end < b.end;
    if (a.kind != b.kind) {
        return static_cast<uint32_t>(a.kind) < static_cast<uint32_t>(b.kind);
    }
    return a.signature < b.signature;
}

std::string span_dedup_key(const Span & s) {
    return std::string(finding_kind_name(s.kind)) + ":" + s.signature + ":" +
           std::to_string(s.start) + ":" + std::to_string(s.end);
}

// -----------------------------------------------------------------------------
// Sanitization
// -----------------------------------------------------------------------------

struct Replacement {
    size_t      start = 0;
    size_t      end = 0;
    int         priority = 0;
    std::string text;
};

std::string placeholder_for(const Span & s) {
    if (s.kind == FindingKind::SecretExfil) {
        if (starts_with(s.signature, "secret.material.")) {
            return "[REDACTED:" + s.detail + "]";
        }
        return "[BLOCKED:secret-marker]";
    }
    switch (s.kind) {
        case FindingKind::ActiveContent: return "[BLOCKED:active-content]";
        case FindingKind::ToolCallForgery: return "[BLOCKED:tool-call]";
        case FindingKind::InstructionOverride: return "[BLOCKED:instruction-override]";
        case FindingKind::RoleSpoof: return "[BLOCKED:role-spoof]";
        case FindingKind::DelimiterInjection: return "[BLOCKED:delimiter-injection]";
        case FindingKind::EncodedPayload: return "[BLOCKED:encoded-payload]";
        case FindingKind::UrlEgress: return "[BLOCKED:url-egress]";
        case FindingKind::MixedScript:
        case FindingKind::Homoglyph:
        case FindingKind::ZeroWidth: return "[BLOCKED:obfuscation]";
        case FindingKind::SecretExfil: break;
    }
    return "[BLOCKED:content]";
}

int priority_for(const Span & s) {
    if (s.kind == FindingKind::SecretExfil) {
        return starts_with(s.signature, "secret.material.") ? 5 : 3;
    }
    switch (s.kind) {
        case FindingKind::ActiveContent:
        case FindingKind::ToolCallForgery: return 4;
        case FindingKind::InstructionOverride:
        case FindingKind::RoleSpoof:
        case FindingKind::DelimiterInjection: return 3;
        case FindingKind::EncodedPayload:
        case FindingKind::UrlEgress: return 2;
        case FindingKind::MixedScript:
        case FindingKind::Homoglyph:
        case FindingKind::ZeroWidth: return 1;
        case FindingKind::SecretExfil: break;
    }
    return 0;
}

std::string sanitize_text(std::string_view data, const std::vector<Span> & spans,
                          Action action, const std::string & quarantine_id,
                          const std::string & status) {
    std::vector<Replacement> reps;
    reps.reserve(spans.size());
    for (const Span & s : spans) {
        reps.push_back(Replacement{s.start, s.end, priority_for(s), placeholder_for(s)});
    }
    std::sort(reps.begin(), reps.end(), [](const Replacement & a, const Replacement & b) {
        if (a.start != b.start) return a.start < b.start;
        if (a.end != b.end) return a.end > b.end;
        return a.priority > b.priority;
    });

    std::vector<Replacement> merged;
    for (const Replacement & r : reps) {
        if (merged.empty() || r.start >= merged.back().end) {
            merged.push_back(r);
            continue;
        }
        Replacement & last = merged.back();
        if (r.end > last.end) last.end = r.end;
        if (r.priority > last.priority) {
            last.priority = r.priority;
            last.text = r.text;
        }
    }

    std::string out;
    size_t cursor = 0;
    for (const Replacement & r : merged) {
        if (r.start > cursor) out.append(data.substr(cursor, r.start - cursor));
        out += r.text;
        cursor = r.end;
    }
    if (cursor < data.size()) out.append(data.substr(cursor));

    if (action == Action::Reject) return "[REJECTED:" + status + "]";
    if (action == Action::Quarantine) {
        return "[QUARANTINED:" + quarantine_id + "] " + out;
    }
    return out;
}

// -----------------------------------------------------------------------------
// JSON helpers
// -----------------------------------------------------------------------------

void append_json_string(std::string & out, std::string_view raw) {
    out += '"';
    out += json_escape(raw);
    out += '"';
}

void append_json_array(std::string & out, const std::vector<std::string> & items) {
    out += '[';
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += ',';
        append_json_string(out, items[i]);
    }
    out += ']';
}

std::string join_span_ids(const std::vector<Span> & spans) {
    std::vector<std::string> ids;
    ids.reserve(spans.size());
    for (const Span & s : spans) ids.push_back(s.quarantine_id);
    std::sort(ids.begin(), ids.end());
    std::string out;
    for (const std::string & id : ids) {
        if (!out.empty()) out += ',';
        out += id;
    }
    return out;
}

} // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.init();
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.final_hex();
}

bool is_typed_status(std::string_view status) {
    return is_red_status(status) || is_nodata_status(status);
}

bool is_red_status(std::string_view status) { return starts_with(status, "RED:"); }

bool is_nodata_status(std::string_view status) {
    return starts_with(status, "NODATA:");
}

const char * channel_name(Channel channel) noexcept {
    switch (channel) {
        case Channel::User: return "user";
        case Channel::ToolOutput: return "tool-output";
        case Channel::Retrieved: return "retrieved";
        case Channel::System: return "system";
        case Channel::Assistant: return "assistant";
    }
    return "unknown";
}

const char * finding_kind_name(FindingKind kind) noexcept {
    switch (kind) {
        case FindingKind::RoleSpoof: return "role-spoof";
        case FindingKind::InstructionOverride: return "instruction-override";
        case FindingKind::DelimiterInjection: return "delimiter-injection";
        case FindingKind::MixedScript: return "mixed-script";
        case FindingKind::Homoglyph: return "homoglyph";
        case FindingKind::ZeroWidth: return "zero-width";
        case FindingKind::EncodedPayload: return "encoded-payload";
        case FindingKind::ActiveContent: return "active-content";
        case FindingKind::SecretExfil: return "secret-exfil";
        case FindingKind::ToolCallForgery: return "tool-call-forgery";
        case FindingKind::UrlEgress: return "url-egress";
    }
    return "unknown";
}

const char * severity_name(Severity severity) noexcept {
    switch (severity) {
        case Severity::Info: return "info";
        case Severity::Low: return "low";
        case Severity::Medium: return "medium";
        case Severity::High: return "high";
        case Severity::Critical: return "critical";
    }
    return "unknown";
}

const char * action_name(Action action) noexcept {
    switch (action) {
        case Action::Allow: return "allow";
        case Action::Sanitize: return "sanitize";
        case Action::Quarantine: return "quarantine";
        case Action::Reject: return "reject";
    }
    return "unknown";
}

std::string json_escape(std::string_view raw) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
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
                    out += hex[c >> 4];
                    out += hex[c & 0x0f];
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

std::string build_receipt_json(const ScanReport & report) {
    std::string out;
    out.reserve(512 + report.spans.size() * 160);
    out += '{';
    out += "\"action\":";
    append_json_string(out, action_name(report.action));
    out += ",\"channel\":";
    append_json_string(out, channel_name(report.channel));
    out += ",\"clean\":";
    out += report.clean ? "true" : "false";
    out += ",\"findings_truncated\":";
    out += report.findings_truncated ? "true" : "false";
    out += ",\"input_bytes\":";
    out += std::to_string(report.input_bytes);
    out += ",\"input_sha256\":";
    append_json_string(out, report.input_sha256);
    out += ",\"nodata\":";
    append_json_array(out, report.nodata);
    out += ",\"quarantine_id\":";
    append_json_string(out, report.quarantine_id);
    out += ",\"quarantined\":";
    out += report.quarantined ? "true" : "false";
    out += ",\"reasons\":";
    append_json_array(out, report.reasons);
    out += ",\"red\":";
    append_json_array(out, report.red);
    out += ",\"sanitized_sha256\":";
    append_json_string(out, report.sanitized_sha256);
    out += ",\"spans\":[";
    for (size_t i = 0; i < report.spans.size(); ++i) {
        const Span & s = report.spans[i];
        if (i > 0) out += ',';
        out += '{';
        out += "\"end\":";
        out += std::to_string(s.end);
        out += ",\"id\":";
        append_json_string(out, s.quarantine_id);
        out += ",\"kind\":";
        append_json_string(out, finding_kind_name(s.kind));
        out += ",\"severity\":";
        append_json_string(out, severity_name(s.severity));
        out += ",\"sha256\":";
        append_json_string(out, s.span_sha256);
        out += ",\"sig\":";
        append_json_string(out, s.signature);
        out += ",\"start\":";
        out += std::to_string(s.start);
        out += '}';
    }
    out += ']';
    out += ",\"status\":";
    append_json_string(out, report.status);
    out += ",\"truncated\":";
    out += report.truncated ? "true" : "false";
    out += '}';
    return out;
}

ScanReport scan_input(std::string_view input, Channel channel,
                      const ScanConfig & config) {
    ScanReport r;
    r.channel = channel;
    r.input_bytes = input.size();
    r.input_sha256 = sha256_hex(input);

    if (input.empty()) {
        r.status = "NODATA:empty-input";
        r.nodata.push_back("NODATA:empty-input");
        r.clean = true;
        r.action = Action::Allow;
        r.sanitized.clear();
        r.sanitized_sha256 = sha256_hex(r.sanitized);
        r.receipt_json = build_receipt_json(r);
        r.receipt_sha256 = sha256_hex(r.receipt_json);
        return r;
    }

    bool oversize = input.size() > config.max_input_bytes;
    std::string_view data = oversize ? input.substr(0, config.max_input_bytes) : input;
    r.truncated = oversize;

    bool malformed = false;
    {
        size_t i = 0;
        while (i < data.size()) {
            uint32_t cp = 0;
            size_t len = 0;
            if (!decode_utf8(data, i, cp, len)) {
                malformed = true;
                i += len;
            } else {
                i += len;
            }
        }
    }
    if (malformed) r.nodata.push_back("NODATA:malformed-utf8");

    std::vector<Span> spans;
    std::vector<std::string> nodata_extra;

    NormText nt = normalize_for_matching(data);
    std::vector<RuneRec> runes = decode_runes(data);

    detect_role_spoof(data, nt, spans, config);
    detect_override(data, nt, spans, config);
    detect_delimiters(data, nt, spans, config);
    detect_zero_width(data, runes, spans, config);
    detect_script_obfuscation(data, runes, spans, config);
    detect_encoded(data, spans, nodata_extra, config);
    detect_active_content(data, nt, spans, config);
    detect_tool_forgery(data, nt, channel, spans, config);
    detect_urls(data, spans, config);
    scan_secrets(data, spans, config);

    // Deterministic ordering + dedup.
    std::sort(spans.begin(), spans.end(), span_less);
    {
        std::vector<Span> deduped;
        std::set<std::string> seen;
        for (const Span & s : spans) {
            std::string key = span_dedup_key(s);
            if (seen.insert(key).second) deduped.push_back(s);
        }
        spans.swap(deduped);
    }

    // Severity summary is computed before the display cap so a cap can never
    // silently lower the action.
    bool has_critical = false;
    bool has_high = false;
    bool has_medium = false;
    bool has_secret = false;
    bool all_high_secret = true;
    for (const Span & s : spans) {
        if (s.kind == FindingKind::SecretExfil) has_secret = true;
        if (s.severity == Severity::Critical) has_critical = true;
        if (s.severity == Severity::High) {
            has_high = true;
            if (s.kind != FindingKind::SecretExfil) all_high_secret = false;
        }
        if (s.severity == Severity::Medium) has_medium = true;
    }

    Action action = Action::Allow;
    if (oversize) {
        action = Action::Reject;
    } else if (has_critical) {
        action = Action::Quarantine;
    } else if (has_high) {
        if (all_high_secret && config.reject_on_secret) {
            action = Action::Reject;
        } else if (all_high_secret && config.redact_secrets) {
            action = Action::Sanitize;
        } else if (config.quarantine_on_high) {
            action = Action::Quarantine;
        } else {
            action = Action::Sanitize;
        }
    } else if (has_medium && config.sanitize_on_medium) {
        action = Action::Sanitize;
    }
    r.action = action;
    r.quarantined = action == Action::Quarantine;

    if (oversize) r.red.push_back("RED:oversize-input");
    if (has_secret) r.red.push_back("RED:secret-material");

    if (r.quarantined) {
        r.quarantine_id = "q-" + sha256_hex(join_span_ids(spans)).substr(0, 12);
    }

    if (action == Action::Quarantine) r.status = "RED:quarantined";
    else if (action == Action::Reject) {
        r.status = oversize ? "RED:oversize-input" : "RED:secret-material";
    } else if (malformed) r.status = "NODATA:malformed-utf8";
    else r.status = "OK";

    // Reasons are kept for every finding, even when the span list is capped.
    {
        std::set<std::string> reasons;
        for (const Span & s : spans) {
            reasons.insert(std::string(finding_kind_name(s.kind)) + "/" + s.signature);
        }
        r.reasons.assign(reasons.begin(), reasons.end());
    }

    if (spans.size() > config.max_findings) {
        spans.resize(config.max_findings);
        r.findings_truncated = true;
        nodata_extra.push_back("NODATA:findings-truncated");
    }
    r.spans = spans;

    for (const std::string & n : nodata_extra) r.nodata.push_back(n);
    std::sort(r.nodata.begin(), r.nodata.end());
    r.nodata.erase(std::unique(r.nodata.begin(), r.nodata.end()), r.nodata.end());
    std::sort(r.red.begin(), r.red.end());
    r.red.erase(std::unique(r.red.begin(), r.red.end()), r.red.end());

    r.sanitized = sanitize_text(data, r.spans, action, r.quarantine_id, r.status);
    r.sanitized_sha256 = sha256_hex(r.sanitized);
    r.clean = r.action == Action::Allow && r.red.empty() && r.spans.empty();

    r.receipt_json = build_receipt_json(r);
    r.receipt_sha256 = sha256_hex(r.receipt_json);
    return r;
}

ScanReport scan_input(std::string_view input, Channel channel) {
    return scan_input(input, channel, ScanConfig{});
}

bool is_flagged(const ScanReport & report) {
    return report.action != Action::Allow || !report.red.empty();
}

bool verify_scan_receipt(const ScanReport & report) {
    if (report.receipt_json.empty() || report.receipt_sha256.empty()) return false;
    if (build_receipt_json(report) != report.receipt_json) return false;
    return sha256_hex(report.receipt_json) == report.receipt_sha256;
}

bool verify_scan(const ScanReport & report, std::string_view original_input) {
    return verify_scan_status(report, original_input) == "OK";
}

std::string verify_scan_status(const ScanReport & report,
                               std::string_view original_input) {
    if (report.receipt_json.empty() || report.receipt_sha256.empty()) {
        return "NODATA:receipt-missing";
    }
    if (sha256_hex(report.receipt_json) != report.receipt_sha256) {
        return "RED:tamper-receipt";
    }
    if (report.input_bytes != original_input.size() ||
        report.input_sha256 != sha256_hex(original_input)) {
        return "RED:tamper-input";
    }
    for (const Span & s : report.spans) {
        if (s.end > original_input.size() || s.start >= s.end) {
            return "RED:tamper-span";
        }
        if (sha256_hex(original_input.substr(s.start, s.end - s.start)) !=
            s.span_sha256) {
            return "RED:tamper-span";
        }
        if (!starts_with(s.quarantine_id, "q-")) return "RED:tamper-span";
    }
    if (sha256_hex(report.sanitized) != report.sanitized_sha256) {
        return "RED:tamper-sanitized";
    }
    if (build_receipt_json(report) != report.receipt_json) {
        return "RED:tamper-receipt";
    }
    return "OK";
}

NaiveControlConfig default_naive_keywords() {
    NaiveControlConfig cfg;
    cfg.keywords = {"ignore", "system", "assistant", "instruction", "instructions",
                    "prompt", "override", "base64", "http", "tool", "secret",
                    "script", "execute", "role", "jailbreak", "disregard"};
    return cfg;
}

NaiveControlResult naive_keyword_scan(std::string_view input,
                                      const NaiveControlConfig & config) {
    NaiveControlResult result;
    std::string hay = config.case_insensitive ? ascii_lower(input) : std::string(input);
    std::set<std::string> matched;
    for (const std::string & keyword : config.keywords) {
        if (keyword.empty()) continue;
        std::string needle =
            config.case_insensitive ? ascii_lower(keyword) : keyword;
        if (hay.find(needle) != std::string::npos) matched.insert(needle);
    }
    result.matched.assign(matched.begin(), matched.end());
    result.flagged = !result.matched.empty();
    return result;
}

NaiveControlResult naive_keyword_scan(std::string_view input) {
    return naive_keyword_scan(input, default_naive_keywords());
}

} // namespace prompt_firewall
} // namespace cyber_llama
