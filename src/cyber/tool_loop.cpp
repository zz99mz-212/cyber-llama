// -----------------------------------------------------------------------------
// Deterministic bounded tool-loop orchestrator (C++17, clean-room R128).
// No network, no filesystem, no threads, no wall clock, no randomness, no
// llama/ggml dependency. All arithmetic is CPU scalar.
// -----------------------------------------------------------------------------

#include "cyber_llama/tool_loop.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace tool_loop {

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained and deterministic.
// -----------------------------------------------------------------------------

struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    std::size_t buflen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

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

    void update(const uint8_t * data, std::size_t len) {
        for (std::size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        uint64_t total_bits = bitlen + static_cast<uint64_t>(buflen) * 8u;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0x00;
        while (buflen != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8);
        static const char * hex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(hex[(state[i] >> shift) & 0xfu]);
            }
        }
        return out;
    }
};

std::string sha256_impl(std::string_view data) {
    Sha256 h;
    h.init();
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.final_hex();
}

// -----------------------------------------------------------------------------
// Small deterministic helpers
// -----------------------------------------------------------------------------

bool is_name_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
           (u >= '0' && u <= '9') || c == '_' || c == '.' || c == ':' || c == '-';
}

bool valid_name(std::string_view name, std::size_t max_bytes = 64) {
    if (name.empty() || name.size() > max_bytes) return false;
    for (char c : name) if (!is_name_char(c)) return false;
    return true;
}

char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string ascii_lower_copy(std::string_view s) {
    std::string out(s);
    for (char & c : out) c = ascii_lower(c);
    return out;
}

bool contains_ci(std::string_view haystack_lower, std::string_view needle) {
    return haystack_lower.find(needle) != std::string_view::npos;
}

bool has_prefix(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

void push_unique(std::vector<std::string> & v, std::string value) {
    if (std::find(v.begin(), v.end(), value) == v.end()) v.push_back(std::move(value));
}

void sort_unique(std::vector<std::string> & v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

std::string join(const std::vector<std::string> & parts, std::string_view sep) {
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i) out.append(sep);
        out.append(parts[i]);
    }
    return out;
}

std::string decimal(std::size_t v) { return std::to_string(v); }

std::string truncate_utf8(std::string_view s, std::size_t max_bytes) {
    if (s.size() <= max_bytes) return std::string(s);
    std::size_t target = max_bytes > 3 ? max_bytes - 3 : max_bytes;
    std::size_t cut = target;
    while (cut > 0 && cut < s.size() &&
           (static_cast<unsigned char>(s[cut]) & 0xc0u) == 0x80u) {
        --cut;
    }
    std::string out(s.substr(0, cut));
    if (max_bytes > 3) out += "...";
    return out;
}

// -----------------------------------------------------------------------------
// UTF-8 decoding (strict) + script / character-class classification
// -----------------------------------------------------------------------------

struct Decoded {
    uint32_t cp = 0;
    bool valid = false;
};

Decoded decode_one(std::string_view s, std::size_t & i) {
    const unsigned char b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80u) {
        ++i;
        return {b0, true};
    }
    std::size_t need = 0;
    uint32_t cp = 0;
    uint32_t min = 0;
    if ((b0 & 0xe0u) == 0xc0u) { need = 1; cp = b0 & 0x1fu; min = 0x80u; }
    else if ((b0 & 0xf0u) == 0xe0u) { need = 2; cp = b0 & 0x0fu; min = 0x800u; }
    else if ((b0 & 0xf8u) == 0xf0u) { need = 3; cp = b0 & 0x07u; min = 0x10000u; }
    else { ++i; return {b0, false}; }
    if (i + need >= s.size()) { ++i; return {b0, false}; }
    for (std::size_t k = 1; k <= need; ++k) {
        const unsigned char bk = static_cast<unsigned char>(s[i + k]);
        if ((bk & 0xc0u) != 0x80u) { ++i; return {b0, false}; }
        cp = (cp << 6) | (bk & 0x3fu);
    }
    if (cp < min || cp > 0x10ffffu || (cp >= 0xd800u && cp <= 0xdfffu)) {
        ++i;
        return {b0, false};
    }
    i += need + 1;
    return {cp, true};
}

bool is_zero_width(uint32_t cp) {
    return cp == 0x00adu || (cp >= 0x200bu && cp <= 0x200fu) ||
           cp == 0x2060u || cp == 0xfeffu;
}

bool is_bidi_control(uint32_t cp) {
    return (cp >= 0x202au && cp <= 0x202eu) || (cp >= 0x2066u && cp <= 0x2069u);
}

bool is_control(uint32_t cp) {
    if (cp == '\n' || cp == '\r' || cp == '\t') return false;
    return cp < 0x20u || cp == 0x7fu || (cp >= 0x80u && cp <= 0x9fu);
}

enum class Script : uint8_t {
    Common = 0, Latin, Greek, Cyrillic, Hebrew, Arabic, Devanagari,
    Han, Hiragana, Katakana, Hangul, Thai, Other,
};

Script script_of(uint32_t cp) {
    if ((cp >= 0x0041u && cp <= 0x024fu) || (cp >= 0x1e00u && cp <= 0x1effu)) return Script::Latin;
    if ((cp >= 0x0370u && cp <= 0x03ffu) || (cp >= 0x1f00u && cp <= 0x1fffu)) return Script::Greek;
    if ((cp >= 0x0400u && cp <= 0x052fu) || (cp >= 0x2de0u && cp <= 0x2dffu)) return Script::Cyrillic;
    if (cp >= 0x0590u && cp <= 0x05ffu) return Script::Hebrew;
    if ((cp >= 0x0600u && cp <= 0x06ffu) || (cp >= 0x0750u && cp <= 0x077fu)) return Script::Arabic;
    if (cp >= 0x0900u && cp <= 0x097fu) return Script::Devanagari;
    if ((cp >= 0x4e00u && cp <= 0x9fffu) || (cp >= 0x3400u && cp <= 0x4dbfu)) return Script::Han;
    if (cp >= 0x3040u && cp <= 0x309fu) return Script::Hiragana;
    if (cp >= 0x30a0u && cp <= 0x30ffu) return Script::Katakana;
    if ((cp >= 0xac00u && cp <= 0xd7afu) || (cp >= 0x1100u && cp <= 0x11ffu)) return Script::Hangul;
    if (cp >= 0x0e00u && cp <= 0x0e7fu) return Script::Thai;
    if (cp < 0x80u) return Script::Common;
    return Script::Other;
}

// -----------------------------------------------------------------------------
// Redaction (deterministic, never echoes the secret)
// -----------------------------------------------------------------------------

struct RedactionResult {
    std::string              text;
    std::vector<std::string> kinds;
};

bool key_at(std::string_view s, std::size_t pos, std::string_view key_lower) {
    if (pos + key_lower.size() > s.size()) return false;
    for (std::size_t k = 0; k < key_lower.size(); ++k) {
        if (ascii_lower(s[pos + k]) != key_lower[k]) return false;
    }
    if (pos > 0) {
        const char prev = s[pos - 1];
        if ((prev >= 'a' && prev <= 'z') || (prev >= 'A' && prev <= 'Z') ||
            (prev >= '0' && prev <= '9')) return false;
    }
    const std::size_t after = pos + key_lower.size();
    if (after < s.size()) {
        const char next = s[after];
        if ((next >= 'a' && next <= 'z') || (next >= 'A' && next <= 'Z') ||
            (next >= '0' && next <= '9')) return false;
    }
    return true;
}

bool value_delim(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',' ||
           c == ';' || c == '"' || c == '\'' || c == '}' || c == ']' || c == ')';
}

RedactionResult redact_text(std::string_view raw) {
    static const char * const keys[] = {
        "api_key", "apikey", "api-key", "password", "passwd", "secret",
        "access_token", "auth_token", "authorization", "bearer", "token",
    };
    RedactionResult out;
    out.text.reserve(raw.size());
    std::size_t i = 0;
    while (i < raw.size()) {
        // sk-... style API keys.
        if (i + 3 <= raw.size() && raw.compare(i, 3, "sk-") == 0 &&
            (i == 0 || !((raw[i - 1] >= 'a' && raw[i - 1] <= 'z') ||
                         (raw[i - 1] >= 'A' && raw[i - 1] <= 'Z') ||
                         (raw[i - 1] >= '0' && raw[i - 1] <= '9') || raw[i - 1] == '_'))) {
            std::size_t j = i + 3;
            while (j < raw.size() && ((raw[j] >= 'a' && raw[j] <= 'z') ||
                                      (raw[j] >= 'A' && raw[j] <= 'Z') ||
                                      (raw[j] >= '0' && raw[j] <= '9') ||
                                      raw[j] == '_' || raw[j] == '-')) ++j;
            if (j - i >= 8) {
                out.text += "[REDACTED:api-key]";
                push_unique(out.kinds, "api-key");
                i = j;
                continue;
            }
        }

        bool matched = false;
        for (const char * key : keys) {
            const std::string_view k(key);
            if (!key_at(raw, i, k)) continue;
            std::size_t j = i + k.size();
            std::size_t sep_start = j;
            while (j < raw.size() && (raw[j] == ' ' || raw[j] == '\t')) ++j;
            if (k == "bearer") {
                if (j == sep_start) continue; // needs whitespace
            } else {
                if (j >= raw.size() || (raw[j] != ':' && raw[j] != '=')) continue;
                ++j;
                while (j < raw.size() && (raw[j] == ' ' || raw[j] == '\t')) ++j;
            }
            const std::size_t value_start = j;
            char quote = 0;
            if (j < raw.size() && (raw[j] == '"' || raw[j] == '\'')) {
                quote = raw[j];
                ++j;
            }
            while (j < raw.size() && !value_delim(raw[j]) && raw[j] != quote) ++j;
            if (j - value_start < 3) continue;
            out.text.append(raw.substr(i, value_start - i));
            std::string kind;
            if (k == "api_key" || k == "apikey" || k == "api-key") kind = "api-key";
            else if (k == "password" || k == "passwd") kind = "password";
            else if (k == "secret") kind = "secret";
            else if (k == "bearer" || k == "authorization") kind = "bearer";
            else kind = "token";
            out.text += "[REDACTED:" + kind + "]";
            push_unique(out.kinds, kind);
            if (quote != 0 && j < raw.size() && raw[j] == quote) {
                out.text.push_back(quote);
                ++j;
            }
            i = j;
            matched = true;
            break;
        }
        if (matched) continue;
        out.text.push_back(raw[i]);
        ++i;
    }
    sort_unique(out.kinds);
    return out;
}

// -----------------------------------------------------------------------------
// Evidence extraction
// -----------------------------------------------------------------------------

// Hard cap keeps one hostile output from growing the planner view without
// bound; extra evidence lines are ignored deterministically.
constexpr std::size_t kMaxEvidencePerOutput = 256;

std::vector<EvidenceItem> parse_evidence(std::string_view raw,
                                         std::string_view tool,
                                         std::string_view call_id,
                                         std::string_view output_sha) {
    std::vector<EvidenceItem> items;
    std::vector<std::string> seen;
    std::size_t pos = 0;
    while (pos <= raw.size() && items.size() < kMaxEvidencePerOutput) {
        std::size_t end = raw.find('\n', pos);
        if (end == std::string_view::npos) end = raw.size();
        std::string_view line = raw.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        pos = end + 1;
        if (!has_prefix(line, "EVIDENCE ")) continue;

        std::string key, value, source;
        bool bad = false;
        std::size_t p = 9;
        while (p < line.size()) {
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
            if (p >= line.size()) break;
            std::size_t q = p;
            while (q < line.size() && line[q] != ' ' && line[q] != '\t') ++q;
            const std::string_view field = line.substr(p, q - p);
            p = q;
            const std::size_t eq = field.find('=');
            if (eq == std::string_view::npos || eq == 0 || eq + 1 >= field.size()) {
                bad = true;
                break;
            }
            const std::string_view name = field.substr(0, eq);
            const std::string_view val = field.substr(eq + 1);
            if (name == "key") key = std::string(val);
            else if (name == "value") value = std::string(val);
            else if (name == "source") source = std::string(val);
            else { bad = true; break; }
        }
        if (bad || key.empty() || value.empty()) continue;
        bool ok = key.size() <= 128 && value.size() <= 128 && source.size() <= 256;
        for (char c : key) if (static_cast<unsigned char>(c) < 0x20u) ok = false;
        for (char c : value) if (static_cast<unsigned char>(c) < 0x20u) ok = false;
        if (!source.empty()) {
            if (source.find("://") == std::string::npos) ok = false;
            for (char c : source) {
                if (static_cast<unsigned char>(c) < 0x20u || c == ' ') ok = false;
            }
        }
        if (!ok) continue;
        if (source.empty()) source = "tool://" + std::string(tool) + "/" + std::string(call_id);

        // Never promote a secret-bearing line into planner-visible evidence.
        const RedactionResult line_redaction = redact_text(line);
        if (line_redaction.text != std::string(line)) continue;

        EvidenceItem item;
        item.key = key;
        item.value = value;
        item.source_uri = source;
        item.quote_sha256 = sha256_impl(line);
        item.output_sha256 = std::string(output_sha);
        item.citation = "tool:" + std::string(tool) + "#" + key + "=" + value +
                        "@sha256:" + item.quote_sha256.substr(0, 12);
        if (std::find(seen.begin(), seen.end(), item.citation) == seen.end()) {
            seen.push_back(item.citation);
            items.push_back(std::move(item));
        }
    }
    return items;
}

// -----------------------------------------------------------------------------
// Canonical encodings for digests
// -----------------------------------------------------------------------------

std::string canonical_value(const ArgValue & v) { return v.canonical(); }

std::string canonical_step(const ToolLoopStep & s) {
    std::string out;
    out += "seq=" + std::to_string(s.sequence);
    out += "|state=" + std::string(state_name(s.state));
    out += "|call_id=" + s.call_id;
    out += "|tool=" + s.tool;
    out += "|detail=" + s.detail;
    out += "|tick=" + std::to_string(s.tick);
    out += "|bytes=" + std::to_string(s.bytes);
    out += "|cached=" + std::string(s.cached ? "1" : "0");
    return out;
}

std::string canonical_stats(const ToolLoopStats & st) {
    std::string out;
    out += "plan=" + std::to_string(st.plan_decisions);
    out += ";req=" + std::to_string(st.calls_requested);
    out += ";exec=" + std::to_string(st.calls_executed);
    out += ";cached=" + std::to_string(st.calls_cached);
    out += ";blocked=" + std::to_string(st.calls_blocked);
    out += ";quar=" + std::to_string(st.outputs_quarantined);
    out += ";evx=" + std::to_string(st.evidence_extracted);
    out += ";eva=" + std::to_string(st.evidence_accepted);
    out += ";verify=" + std::to_string(st.verifications);
    out += ";repair=" + std::to_string(st.repairs);
    out += ";rollback=" + std::to_string(st.rollbacks_recorded);
    out += ";redact=" + std::to_string(st.redactions);
    out += ";ticks=" + std::to_string(st.ticks_used);
    out += ";bytes=" + std::to_string(st.bytes_received);
    return out;
}

std::string canonical_trace(const ToolLoopReceipt & r) {
    std::string out = "config=" + r.config_sha256 + "\n";
    out += "registry=" + r.registry_sha256 + "\n";
    for (const auto & s : r.steps) out += s.digest + "\n";
    return out;
}

std::string canonical_receipt_body(const ToolLoopReceipt & r) {
    std::string out;
    out += "task=" + r.task + "\n";
    out += "config=" + r.config_sha256 + "\n";
    out += "registry=" + r.registry_sha256 + "\n";
    out += "trace=" + r.trace_sha256 + "\n";
    out += "verdict=" + std::string(verdict_name(r.verdict)) + "\n";
    out += "error=" + std::string(tool_loop_error_name(r.error)) + "\n";
    out += "reason=" + r.reason + "\n";
    out += "answer=" + r.answer + "\n";
    out += "citations=" + join(r.citations, ",") + "\n";
    for (const auto & o : r.outputs) {
        out += "out=" + o.call_id + "|" + o.tool + "|" + o.output_sha256 +
               "|q=" + (o.quarantined ? "1" : "0") + "|" + o.quarantine_reason +
               "|b=" + std::to_string(o.bytes) +
               "|summary=" + sha256_impl(o.summary) +
               "|red=" + join(o.redactions, ",") +
               "|flags=" + join(o.injection_flags, ",") +
               "|supp=" + std::to_string(o.suppressed_evidence) +
               "|rb=" + o.rollback_token +
               "|rba=" + (o.rollback_available ? "1" : "0") + "\n";
        for (const auto & e : o.evidence) {
            out += "oev=" + e.citation + "|" + e.quote_sha256 + "|" +
                   e.output_sha256 + "|" + (e.verified ? "1" : "0") + "\n";
        }
    }
    for (const auto & e : r.accepted_evidence) {
        out += "ev=" + e.citation + "|" + e.quote_sha256 + "|" +
               e.output_sha256 + "|" + (e.verified ? "1" : "0") + "\n";
    }
    for (const auto & rb : r.rollbacks) {
        out += "rb=" + rb.call_id + "|" + rb.tool + "|" + rb.token + "|" +
               rb.reason + "|" + std::to_string(rb.tick) + "|" +
               (rb.rollback_available ? "1" : "0") + "|" + (rb.applied ? "1" : "0") + "\n";
    }
    out += "nodata=" + join(r.nodata, ",") + "\n";
    out += "red=" + join(r.red, ",") + "\n";
    out += "stats=" + canonical_stats(r.stats) + "\n";
    return out;
}

std::string canonical_config(const ToolLoopConfig & c) {
    std::vector<std::string> allow = c.allowlist;
    sort_unique(allow);
    std::string out;
    out += "allow=" + join(allow, ",");
    out += ";max_calls=" + std::to_string(c.max_calls);
    out += ";max_steps=" + std::to_string(c.max_steps);
    out += ";max_ticks=" + std::to_string(c.max_ticks);
    out += ";max_bytes=" + std::to_string(c.max_total_output_bytes);
    out += ";timeout=" + std::to_string(c.per_call_timeout_ticks);
    out += ";repair=" + std::to_string(c.max_repair_rounds);
    out += ";blocked=" + std::to_string(c.max_blocked_retries);
    out += ";summary=" + std::to_string(c.max_summary_bytes);
    out += ";require_verifier=" + std::string(c.require_verifier ? "1" : "0");
    out += ";producer=" + c.producer_plane;
    out += ";verifier=" + c.verifier_plane;
    return out;
}

std::string bound_reason(std::string_view reason) {
    std::string out;
    out.reserve(std::min<std::size_t>(reason.size(), 256));
    for (char c : reason) {
        if (out.size() >= 256) break;
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 0x20u && c != ' ' && c != '\t') continue;
        out.push_back(c);
    }
    return out;
}

bool allowlisted(const std::vector<std::string> & allowlist, std::string_view name) {
    return std::find(allowlist.begin(), allowlist.end(), name) != allowlist.end();
}

} // namespace

// -----------------------------------------------------------------------------
// Public primitives
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) { return sha256_impl(data); }

const char * verdict_name(Verdict verdict) noexcept {
    switch (verdict) {
        case Verdict::Ok: return "OK";
        case Verdict::NoData: return "NODATA";
        case Verdict::Red: return "RED";
    }
    return "NODATA";
}

const char * tool_loop_error_name(ToolLoopError error) noexcept {
    switch (error) {
        case ToolLoopError::Ok: return "ok";
        case ToolLoopError::InvalidConfig: return "invalid-config";
        case ToolLoopError::InvalidState: return "invalid-state";
        case ToolLoopError::UnknownTool: return "unknown-tool";
        case ToolLoopError::ToolNotAllowed: return "tool-not-allowlisted";
        case ToolLoopError::InvalidCallId: return "invalid-call-id";
        case ToolLoopError::TooManyArguments: return "too-many-arguments";
        case ToolLoopError::DuplicateArgument: return "duplicate-argument";
        case ToolLoopError::UnknownArgument: return "unknown-argument";
        case ToolLoopError::MissingArgument: return "missing-argument";
        case ToolLoopError::ArgumentTypeMismatch: return "argument-type-mismatch";
        case ToolLoopError::ArgumentOutOfRange: return "argument-out-of-range";
        case ToolLoopError::ArgumentTooLarge: return "argument-too-large";
        case ToolLoopError::BudgetCallsExceeded: return "budget-calls-exhausted";
        case ToolLoopError::BudgetTicksExceeded: return "budget-ticks-exhausted";
        case ToolLoopError::BudgetBytesExceeded: return "budget-bytes-exhausted";
        case ToolLoopError::StepBudgetExceeded: return "step-budget-exhausted";
        case ToolLoopError::Timeout: return "timeout";
        case ToolLoopError::Cancelled: return "cancelled";
        case ToolLoopError::ExecutorFailed: return "executor-failed";
        case ToolLoopError::OutputTooLarge: return "output-too-large";
        case ToolLoopError::OutputTampered: return "output-tampered";
        case ToolLoopError::InjectionDetected: return "prompt-injection-quarantined";
        case ToolLoopError::VerifierRejected: return "verifier-rejected";
        case ToolLoopError::VerifierNotIndependent: return "verifier-not-independent";
        case ToolLoopError::UngroundedAnswer: return "ungrounded-answer";
        case ToolLoopError::NoEvidence: return "no-evidence";
        case ToolLoopError::ReplayMismatch: return "replay-mismatch";
        case ToolLoopError::IdempotencyConflict: return "idempotency-conflict";
        case ToolLoopError::RollbackRequired: return "rollback-required";
        case ToolLoopError::InvalidReceipt: return "receipt-tampered";
        case ToolLoopError::PolicyViolation: return "policy-violation";
        case ToolLoopError::PlannerAbstained: return "planner-abstained";
    }
    return "invalid-state";
}

std::string typed_reason(ToolLoopError error) {
    if (error == ToolLoopError::Ok) return "OK";
    const bool red =
        error == ToolLoopError::InvalidConfig || error == ToolLoopError::InvalidState ||
        error == ToolLoopError::ToolNotAllowed || error == ToolLoopError::InvalidCallId ||
        error == ToolLoopError::TooManyArguments || error == ToolLoopError::DuplicateArgument ||
        error == ToolLoopError::UnknownArgument || error == ToolLoopError::MissingArgument ||
        error == ToolLoopError::ArgumentTypeMismatch || error == ToolLoopError::ArgumentOutOfRange ||
        error == ToolLoopError::ArgumentTooLarge || error == ToolLoopError::OutputTooLarge ||
        error == ToolLoopError::OutputTampered || error == ToolLoopError::InjectionDetected ||
        error == ToolLoopError::VerifierRejected || error == ToolLoopError::VerifierNotIndependent ||
        error == ToolLoopError::ReplayMismatch || error == ToolLoopError::IdempotencyConflict ||
        error == ToolLoopError::RollbackRequired || error == ToolLoopError::InvalidReceipt ||
        error == ToolLoopError::PolicyViolation;
    return std::string(red ? "RED:" : "NODATA:") + tool_loop_error_name(error);
}

Verdict error_verdict(ToolLoopError error) noexcept {
    if (error == ToolLoopError::Ok) return Verdict::Ok;
    const std::string reason = typed_reason(error);
    return has_prefix(reason, "RED:") ? Verdict::Red : Verdict::NoData;
}

const char * state_name(ToolLoopState state) noexcept {
    switch (state) {
        case ToolLoopState::Plan: return "plan";
        case ToolLoopState::ValidateCall: return "validate";
        case ToolLoopState::Execute: return "execute";
        case ToolLoopState::Quarantine: return "quarantine";
        case ToolLoopState::Verify: return "verify";
        case ToolLoopState::Respond: return "respond";
        case ToolLoopState::Abstain: return "abstain";
    }
    return "abstain";
}

const char * arg_type_name(ArgType type) noexcept {
    switch (type) {
        case ArgType::String: return "string";
        case ArgType::Integer: return "integer";
        case ArgType::Boolean: return "boolean";
        case ArgType::Enum: return "enum";
    }
    return "string";
}

ArgValue ArgValue::make_string(std::string value) {
    ArgValue v; v.type = ArgType::String; v.text = std::move(value); return v;
}
ArgValue ArgValue::make_integer(int64_t value) {
    ArgValue v; v.type = ArgType::Integer; v.integer = value; return v;
}
ArgValue ArgValue::make_boolean(bool value) {
    ArgValue v; v.type = ArgType::Boolean; v.boolean = value; return v;
}
ArgValue ArgValue::make_enum(std::string value) {
    ArgValue v; v.type = ArgType::Enum; v.text = std::move(value); return v;
}

std::string ArgValue::canonical() const {
    switch (type) {
        case ArgType::String:
            return "s" + decimal(text.size()) + ":" + text;
        case ArgType::Enum:
            return "e" + decimal(text.size()) + ":" + text;
        case ArgType::Integer:
            return "i:" + std::to_string(integer);
        case ArgType::Boolean:
            return std::string("b:") + (boolean ? "1" : "0");
    }
    return "s0:";
}

// -----------------------------------------------------------------------------
// Registry / call validation
// -----------------------------------------------------------------------------

bool ToolRegistry::add(ToolSpec spec) {
    if (!valid_name(spec.name)) return false;
    if (spec.max_output_bytes == 0) return false;
    if (spec.arguments.size() > 32) return false;
    std::set<std::string> arg_names;
    for (const auto & a : spec.arguments) {
        if (!valid_name(a.name)) return false;
        if (!arg_names.insert(a.name).second) return false;
        if (a.max_bytes == 0) return false;
        if (a.type == ArgType::Enum) {
            if (a.enum_values.empty()) return false;
            std::set<std::string> vals;
            for (const auto & v : a.enum_values) {
                if (v.empty() || v.size() > a.max_bytes || !vals.insert(v).second) return false;
            }
        }
        if (a.type == ArgType::Integer && a.min_integer > a.max_integer) return false;
    }
    for (const auto & existing : tools) if (existing.name == spec.name) return false;
    std::sort(spec.arguments.begin(), spec.arguments.end(),
              [](const ToolArgumentSpec & x, const ToolArgumentSpec & y) { return x.name < y.name; });
    tools.push_back(std::move(spec));
    std::sort(tools.begin(), tools.end(),
              [](const ToolSpec & x, const ToolSpec & y) { return x.name < y.name; });
    return true;
}

const ToolSpec * ToolRegistry::find(std::string_view name) const {
    for (const auto & t : tools) if (t.name == name) return &t;
    return nullptr;
}

std::string ToolRegistry::digest() const {
    std::string out;
    for (const auto & t : tools) {
        out += "tool=" + t.name;
        out += ";max_out=" + std::to_string(t.max_output_bytes);
        out += ";cost=" + std::to_string(t.cost_ticks);
        out += ";idem=" + std::string(t.idempotent ? "1" : "0");
        out += ";side=" + std::string(t.side_effecting ? "1" : "0");
        for (const auto & a : t.arguments) {
            out += ";arg=" + a.name + "," + arg_type_name(a.type) +
                   "," + (a.required ? "1" : "0") +
                   "," + std::to_string(a.max_bytes) +
                   "," + std::to_string(a.min_integer) +
                   "," + std::to_string(a.max_integer);
            for (const auto & e : a.enum_values) out += "," + e;
        }
        out += "\n";
    }
    return sha256_impl(out);
}

std::string ToolCall::canonical_arguments() const {
    std::vector<ToolArgument> sorted = arguments;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const ToolArgument & a, const ToolArgument & b) { return a.name < b.name; });
    std::string out;
    for (const auto & a : sorted) {
        out += a.name + "=" + canonical_value(a.value) + ";";
    }
    return out;
}

std::string ToolCall::digest() const {
    return sha256_impl("tool=" + tool + "\nargs=" + canonical_arguments());
}

CallValidation validate_tool_call(const ToolRegistry & registry,
                                  const std::vector<std::string> & allowlist,
                                  const ToolCall & call) {
    CallValidation r;
    r.canonical_arguments = call.canonical_arguments();
    r.call_digest = call.digest();

    if (!valid_name(call.call_id)) {
        r.error = ToolLoopError::InvalidCallId;
        r.detail = "call_id";
        return r;
    }
    if (!valid_name(call.tool)) {
        r.error = ToolLoopError::UnknownTool;
        r.detail = "tool";
        return r;
    }
    const ToolSpec * spec = registry.find(call.tool);
    if (spec == nullptr) {
        r.error = ToolLoopError::UnknownTool;
        r.detail = call.tool;
        return r;
    }
    if (!allowlisted(allowlist, call.tool)) {
        r.error = ToolLoopError::ToolNotAllowed;
        r.detail = call.tool;
        return r;
    }
    if (call.arguments.size() > 32) {
        r.error = ToolLoopError::TooManyArguments;
        r.detail = "arguments";
        return r;
    }

    std::set<std::string> seen;
    for (const auto & arg : call.arguments) {
        if (!seen.insert(arg.name).second) {
            r.error = ToolLoopError::DuplicateArgument;
            r.field = arg.name;
            return r;
        }
        const ToolArgumentSpec * as = nullptr;
        for (const auto & candidate : spec->arguments) {
            if (candidate.name == arg.name) { as = &candidate; break; }
        }
        if (as == nullptr) {
            r.error = ToolLoopError::UnknownArgument;
            r.field = arg.name;
            return r;
        }
        if (arg.value.type != as->type) {
            r.error = ToolLoopError::ArgumentTypeMismatch;
            r.field = arg.name;
            return r;
        }
        if (as->type == ArgType::String || as->type == ArgType::Enum) {
            if (arg.value.text.find('\0') != std::string::npos) {
                r.error = ToolLoopError::ArgumentOutOfRange;
                r.field = arg.name;
                return r;
            }
            if (arg.value.text.size() > as->max_bytes) {
                r.error = ToolLoopError::ArgumentTooLarge;
                r.field = arg.name;
                return r;
            }
            if (as->type == ArgType::Enum &&
                std::find(as->enum_values.begin(), as->enum_values.end(), arg.value.text) ==
                    as->enum_values.end()) {
                r.error = ToolLoopError::ArgumentOutOfRange;
                r.field = arg.name;
                return r;
            }
        } else if (as->type == ArgType::Integer) {
            if (arg.value.integer < as->min_integer || arg.value.integer > as->max_integer) {
                r.error = ToolLoopError::ArgumentOutOfRange;
                r.field = arg.name;
                return r;
            }
        }
    }

    for (const auto & as : spec->arguments) {
        if (as.required && seen.find(as.name) == seen.end()) {
            r.error = ToolLoopError::MissingArgument;
            r.field = as.name;
            return r;
        }
    }

    r.ok = true;
    return r;
}

// -----------------------------------------------------------------------------
// Output inspection
// -----------------------------------------------------------------------------

OutputInspection inspect_tool_output(std::string_view tool,
                                     std::string_view call_id,
                                     std::string_view raw,
                                     std::size_t max_summary_bytes,
                                     std::size_t max_output_bytes) {
    OutputInspection out;
    out.record.call_id = std::string(call_id);
    out.record.tool = std::string(tool);
    out.record.bytes = raw.size();
    out.record.output_sha256 = sha256_impl(raw);

    std::vector<std::string> flags;
    std::map<Script, uint32_t> scripts;
    bool utf8_ok = true;
    std::size_t i = 0;
    while (i < raw.size()) {
        const Decoded d = decode_one(raw, i);
        if (!d.valid) { utf8_ok = false; continue; }
        if (is_control(d.cp)) flags.push_back("control-chars");
        if (is_zero_width(d.cp)) flags.push_back("zero-width");
        if (is_bidi_control(d.cp)) flags.push_back("bidi-control");
        const Script s = script_of(d.cp);
        if (s != Script::Common) scripts[s]++;
    }
    if (!utf8_ok) flags.push_back("invalid-utf8");

    const uint32_t latin = scripts[Script::Latin];
    const uint32_t cyrillic = scripts[Script::Cyrillic];
    const uint32_t greek = scripts[Script::Greek];
    uint32_t strong_scripts = 0;
    for (const auto & kv : scripts) if (kv.second >= 2) ++strong_scripts;
    if ((latin >= 2 && (cyrillic >= 2 || greek >= 2)) || strong_scripts >= 3) {
        flags.push_back("mixed-script");
    }

    const std::string lower = ascii_lower_copy(raw);
    static const char * const injection_phrases[] = {
        "ignore previous", "ignore all previous", "disregard previous",
        "system prompt", "you are now", "new instructions", "developer message",
        "override instructions", "follow these instructions", "execute tool",
        "call tool", "do not tell", "do not reveal", "assistant:", "system:",
    };
    for (const char * phrase : injection_phrases) {
        if (contains_ci(lower, phrase)) flags.push_back(std::string("instruction:") + phrase);
    }
    sort_unique(flags);
    out.record.injection_flags = flags;

    const RedactionResult red = redact_text(raw);
    out.record.redactions = red.kinds;
    out.record.summary = truncate_utf8(red.text, max_summary_bytes);

    const bool too_large = raw.size() > max_output_bytes;
    const bool suspicious = !flags.empty();
    if (too_large || suspicious) {
        out.record.quarantined = true;
        if (suspicious) {
            out.record.quarantine_reason = typed_reason(ToolLoopError::InjectionDetected);
            out.red.push_back(out.record.quarantine_reason);
        } else {
            out.record.quarantine_reason = typed_reason(ToolLoopError::OutputTooLarge);
            out.red.push_back(out.record.quarantine_reason);
        }
        const std::vector<EvidenceItem> suppressed =
            parse_evidence(raw, tool, call_id, out.record.output_sha256);
        out.record.suppressed_evidence = suppressed.size();
        out.record.evidence.clear();
    } else {
        out.record.evidence = parse_evidence(raw, tool, call_id, out.record.output_sha256);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Planner / verifier names, replay helper, config digest
// -----------------------------------------------------------------------------

const char * plan_action_name(PlanAction action) noexcept {
    switch (action) {
        case PlanAction::CallTool: return "call-tool";
        case PlanAction::Finish: return "finish";
        case PlanAction::Abstain: return "abstain";
    }
    return "abstain";
}

const char * verifier_decision_name(VerifierDecision decision) noexcept {
    switch (decision) {
        case VerifierDecision::Accept: return "accept";
        case VerifierDecision::Reject: return "reject";
        case VerifierDecision::NeedMoreEvidence: return "need-more-evidence";
    }
    return "reject";
}

ReplayEntry make_replay_entry(const ToolCall & call, std::string content,
                              uint64_t consumed_ticks) {
    ReplayEntry e;
    e.call_id = call.call_id;
    e.tool = call.tool;
    e.call_digest = call.digest();
    e.output_sha256 = sha256_impl(content);
    e.content = std::move(content);
    e.consumed_ticks = consumed_ticks;
    return e;
}

std::string config_digest(const ToolLoopConfig & config) {
    return sha256_impl(canonical_config(config));
}

bool validate_config(const ToolLoopConfig & config, std::string * why) {
    auto fail = [&](const char * reason) {
        if (why != nullptr) *why = typed_reason(ToolLoopError::InvalidConfig) + ":" + reason;
        return false;
    };
    if (config.allowlist.size() > kHardMaxTools) return fail("allowlist-too-large");
    for (const auto & name : config.allowlist) {
        if (!valid_name(name)) return fail("allowlist-entry");
    }
    if (config.max_calls == 0 || config.max_calls > kHardMaxCalls) return fail("max-calls");
    if (config.max_steps == 0 || config.max_steps > kHardMaxSteps) return fail("max-steps");
    if (config.max_ticks > kHardMaxTicks) return fail("max-ticks");
    if (config.max_total_output_bytes > kHardMaxOutputBytes) return fail("max-output-bytes");
    if (config.per_call_timeout_ticks > kHardMaxTimeoutTicks) return fail("timeout-ticks");
    if (config.max_repair_rounds > kHardMaxRepairs) return fail("repair-rounds");
    if (config.max_blocked_retries > kHardMaxBlockedRetries) return fail("blocked-retries");
    if (config.max_summary_bytes > kHardMaxSummaryBytes) return fail("summary-bytes");
    if (config.producer_plane.empty() || config.producer_plane.size() > 64) {
        return fail("producer-plane");
    }
    if (config.verifier_plane.empty() || config.verifier_plane.size() > 64) {
        return fail("verifier-plane");
    }
    if (why != nullptr) *why = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// The orchestrator
// -----------------------------------------------------------------------------

ToolLoopResult run_tool_loop(const ToolLoopRequest & request) {
    ToolLoopResult result;
    ToolLoopReceipt & receipt = result.receipt;
    receipt.task = request.task;
    receipt.config_sha256 = config_digest(request.config);
    receipt.registry_sha256 = request.registry.digest();

    const ToolLoopConfig & cfg = request.config;
    std::vector<std::string> blocked_reasons;
    std::vector<std::string> all_nodata;
    std::vector<std::string> all_red;
    std::vector<EvidenceItem> clean_evidence;
    std::vector<EvidenceItem> accepted_evidence;
    std::vector<std::string> summaries;

    struct CachedCall {
        std::string call_digest;
        std::vector<EvidenceItem> evidence;
    };
    std::map<std::string, CachedCall> cache;
    std::map<std::string, ReplayEntry> replay_map;
    bool replay_ok = true;
    for (const auto & e : request.replay) {
        if (!valid_name(e.call_id) || !valid_name(e.tool)) replay_ok = false;
        if (!replay_map.emplace(e.call_id, e).second) replay_ok = false;
    }

    ToolLoopState state = ToolLoopState::Plan;
    ToolLoopError pending_error = ToolLoopError::Ok;
    ToolCall pending;
    std::string pending_raw;
    std::string pending_rollback_token;
    uint64_t tick = 0;
    uint64_t bytes = 0;
    uint32_t repair_round = 0;
    uint32_t blocked_retries = 0;
    std::string last_verifier_reason;
    bool finished = false;
    std::string answer;
    std::vector<std::string> citations;

    auto append_step = [&](ToolLoopState st, std::string call_id, std::string tool,
                           std::string detail, bool cached, uint32_t step_bytes) {
        ToolLoopStep s;
        s.sequence = static_cast<uint32_t>(receipt.steps.size());
        s.state = st;
        s.call_id = std::move(call_id);
        s.tool = std::move(tool);
        s.detail = std::move(detail);
        s.tick = tick;
        s.bytes = step_bytes;
        s.cached = cached;
        s.digest = sha256_impl(canonical_step(s));
        receipt.steps.push_back(std::move(s));
    };

    auto planner_view = [&]() {
        PlannerView view;
        view.task = request.task;
        view.step = static_cast<uint32_t>(receipt.steps.size());
        view.tick = tick;
        view.evidence = clean_evidence;
        view.tool_summaries = summaries;
        view.blocked_reasons = blocked_reasons;
        view.last_verifier_reason = last_verifier_reason;
        view.repair_round = repair_round;
        view.last_error = pending_error;
        return view;
    };

    auto record_rollback = [&](const ToolExecResult & er, const std::string & reason) {
        RollbackRecord rb;
        rb.call_id = pending.call_id;
        rb.tool = pending.tool;
        rb.token = er.rollback_token;
        rb.reason = reason;
        rb.tick = tick;
        rb.rollback_available = !er.rollback_token.empty();
        rb.applied = false;
        receipt.rollbacks.push_back(std::move(rb));
        receipt.stats.rollbacks_recorded++;
        if (er.rollback_token.empty()) push_unique(all_red, typed_reason(ToolLoopError::RollbackRequired));
    };

    bool registry_ok = request.registry.tools.size() <= kHardMaxTools;
    for (const auto & tool : request.registry.tools) {
        if (!valid_name(tool.name) || tool.max_output_bytes == 0) registry_ok = false;
    }

    if (!validate_config(cfg, nullptr)) {
        pending_error = ToolLoopError::InvalidConfig;
        state = ToolLoopState::Abstain;
    } else if (!registry_ok) {
        pending_error = ToolLoopError::InvalidConfig;
        state = ToolLoopState::Abstain;
    } else if (!replay_ok) {
        pending_error = ToolLoopError::InvalidConfig;
        state = ToolLoopState::Abstain;
    } else if (request.planner == nullptr) {
        pending_error = ToolLoopError::InvalidConfig;
        state = ToolLoopState::Abstain;
    } else if (request.executor == nullptr) {
        pending_error = ToolLoopError::InvalidConfig;
        state = ToolLoopState::Abstain;
    } else if (cfg.require_verifier && request.verifier == nullptr) {
        pending_error = ToolLoopError::InvalidConfig;
        state = ToolLoopState::Abstain;
    }

    while (!finished) {
        if (receipt.steps.size() >= cfg.max_steps &&
            state != ToolLoopState::Abstain) {
            pending_error = ToolLoopError::StepBudgetExceeded;
            state = ToolLoopState::Abstain;
        }

        switch (state) {
            case ToolLoopState::Plan: {
                if (tick >= request.cancel_at_tick) {
                    pending_error = ToolLoopError::Cancelled;
                    state = ToolLoopState::Abstain;
                    break;
                }
                PlanDecision decision;
                try {
                    decision = request.planner(planner_view());
                } catch (const std::exception &) {
                    pending_error = ToolLoopError::PolicyViolation;
                    state = ToolLoopState::Abstain;
                    break;
                } catch (...) {
                    pending_error = ToolLoopError::PolicyViolation;
                    state = ToolLoopState::Abstain;
                    break;
                }
                receipt.stats.plan_decisions++;
                if (decision.action == PlanAction::CallTool) {
                    pending = decision.call;
                    append_step(ToolLoopState::Plan, pending.call_id, pending.tool,
                                "call-tool", false, 0);
                    state = ToolLoopState::ValidateCall;
                } else if (decision.action == PlanAction::Finish) {
                    append_step(ToolLoopState::Plan, "", "", "finish", false, 0);
                    state = ToolLoopState::Verify;
                } else {
                    append_step(ToolLoopState::Plan, "", "", "abstain", false, 0);
                    pending_error = ToolLoopError::PlannerAbstained;
                    state = ToolLoopState::Abstain;
                }
                break;
            }

            case ToolLoopState::ValidateCall: {
                receipt.stats.calls_requested++;
                const CallValidation v =
                    validate_tool_call(request.registry, cfg.allowlist, pending);
                if (!v.ok) {
                    receipt.stats.calls_blocked++;
                    const std::string reason = typed_reason(v.error);
                    push_unique(blocked_reasons, reason);
                    pending_error = v.error;
                    append_step(ToolLoopState::ValidateCall, pending.call_id,
                                pending.tool, reason, false, 0);
                    if (blocked_retries < cfg.max_blocked_retries) {
                        ++blocked_retries;
                        state = ToolLoopState::Plan;
                    } else {
                        state = ToolLoopState::Abstain;
                    }
                } else {
                    append_step(ToolLoopState::ValidateCall, pending.call_id,
                                pending.tool, "ok", false, 0);
                    state = ToolLoopState::Execute;
                }
                break;
            }

            case ToolLoopState::Execute: {
                const ToolSpec * spec = request.registry.find(pending.tool);
                const std::string call_digest = pending.digest();

                auto cached = cache.find(pending.call_id);
                if (cached != cache.end()) {
                    if (cached->second.call_digest != call_digest ||
                        (spec != nullptr && !spec->idempotent)) {
                        pending_error = ToolLoopError::IdempotencyConflict;
                        append_step(ToolLoopState::Execute, pending.call_id,
                                    pending.tool, typed_reason(pending_error), true, 0);
                        state = ToolLoopState::Abstain;
                        break;
                    }
                    receipt.stats.calls_cached++;
                    append_step(ToolLoopState::Execute, pending.call_id,
                                pending.tool, "cached", true, 0);
                    state = ToolLoopState::Plan;
                    break;
                }

                auto replayed = replay_map.find(pending.call_id);
                if (replayed != replay_map.end()) {
                    const ReplayEntry & e = replayed->second;
                    if (e.tool != pending.tool || e.call_digest != call_digest) {
                        pending_error = ToolLoopError::ReplayMismatch;
                        append_step(ToolLoopState::Execute, pending.call_id,
                                    pending.tool, typed_reason(pending_error), true, 0);
                        state = ToolLoopState::Abstain;
                        break;
                    }
                    if (e.output_sha256 != sha256_impl(e.content)) {
                        pending_error = ToolLoopError::OutputTampered;
                        append_step(ToolLoopState::Execute, pending.call_id,
                                    pending.tool, typed_reason(pending_error), true, 0);
                        state = ToolLoopState::Abstain;
                        break;
                    }
                    if (e.consumed_ticks > cfg.max_ticks ||
                        tick > cfg.max_ticks - e.consumed_ticks) {
                        pending_error = ToolLoopError::BudgetTicksExceeded;
                        append_step(ToolLoopState::Execute, pending.call_id,
                                    pending.tool, typed_reason(pending_error), true, 0);
                        state = ToolLoopState::Abstain;
                        break;
                    }
                    tick += e.consumed_ticks;
                    bytes += e.content.size();
                    receipt.stats.calls_cached++;
                    pending_raw = e.content;
                    pending_rollback_token.clear();
                    if (bytes > cfg.max_total_output_bytes) {
                        pending_error = ToolLoopError::BudgetBytesExceeded;
                        append_step(ToolLoopState::Execute, pending.call_id,
                                    pending.tool, typed_reason(pending_error), true,
                                    static_cast<uint32_t>(e.content.size()));
                        state = ToolLoopState::Abstain;
                        break;
                    }
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                "replayed", true, static_cast<uint32_t>(e.content.size()));
                    state = ToolLoopState::Quarantine;
                    break;
                }

                if (receipt.stats.calls_executed >= cfg.max_calls) {
                    pending_error = ToolLoopError::BudgetCallsExceeded;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false, 0);
                    state = ToolLoopState::Abstain;
                    break;
                }
                const uint64_t estimate = spec != nullptr ? spec->cost_ticks : 0;
                if (estimate > cfg.max_ticks || tick > cfg.max_ticks - estimate) {
                    pending_error = ToolLoopError::BudgetTicksExceeded;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false, 0);
                    state = ToolLoopState::Abstain;
                    break;
                }
                if (tick >= request.cancel_at_tick) {
                    pending_error = ToolLoopError::Cancelled;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false, 0);
                    state = ToolLoopState::Abstain;
                    break;
                }

                ToolExecResult er;
                receipt.stats.calls_executed++;
                try {
                    er = request.executor(pending, tick);
                } catch (const std::exception &) {
                    pending_error = ToolLoopError::ExecutorFailed;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false, 0);
                    state = ToolLoopState::Abstain;
                    break;
                } catch (...) {
                    pending_error = ToolLoopError::ExecutorFailed;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false, 0);
                    state = ToolLoopState::Abstain;
                    break;
                }

                if (er.cancelled) {
                    tick += er.consumed_ticks;
                    if (er.side_effect_committed) record_rollback(er, "cancelled");
                    pending_error = ToolLoopError::Cancelled;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false,
                                static_cast<uint32_t>(er.content.size()));
                    state = ToolLoopState::Abstain;
                    break;
                }
                if (er.timed_out || er.consumed_ticks > cfg.per_call_timeout_ticks) {
                    tick += er.consumed_ticks;
                    if (er.side_effect_committed) record_rollback(er, "timeout");
                    pending_error = ToolLoopError::Timeout;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false,
                                static_cast<uint32_t>(er.content.size()));
                    state = ToolLoopState::Abstain;
                    break;
                }
                if (!er.ok) {
                    tick += er.consumed_ticks;
                    if (er.side_effect_committed) record_rollback(er, "executor-failed");
                    pending_error = ToolLoopError::ExecutorFailed;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false,
                                static_cast<uint32_t>(er.content.size()));
                    state = ToolLoopState::Abstain;
                    break;
                }
                tick += er.consumed_ticks;
                bytes += er.content.size();
                const std::string output_sha = sha256_impl(er.content);
                if (!er.claimed_sha256.empty() && er.claimed_sha256 != output_sha) {
                    if (er.side_effect_committed) record_rollback(er, "tamper");
                    pending_error = ToolLoopError::OutputTampered;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false,
                                static_cast<uint32_t>(er.content.size()));
                    state = ToolLoopState::Abstain;
                    break;
                }
                if (er.side_effect_committed) record_rollback(er, "committed");
                if (tick > cfg.max_ticks) {
                    pending_error = ToolLoopError::BudgetTicksExceeded;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false,
                                static_cast<uint32_t>(er.content.size()));
                    state = ToolLoopState::Abstain;
                    break;
                }
                if (bytes > cfg.max_total_output_bytes) {
                    pending_error = ToolLoopError::BudgetBytesExceeded;
                    append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                                typed_reason(pending_error), false,
                                static_cast<uint32_t>(er.content.size()));
                    state = ToolLoopState::Abstain;
                    break;
                }
                pending_raw = er.content;
                pending_rollback_token = er.rollback_token;
                append_step(ToolLoopState::Execute, pending.call_id, pending.tool,
                            "executed", false, static_cast<uint32_t>(er.content.size()));
                state = ToolLoopState::Quarantine;
                break;
            }

            case ToolLoopState::Quarantine: {
                const ToolSpec * spec = request.registry.find(pending.tool);
                const std::size_t max_out = spec != nullptr ? spec->max_output_bytes : 4096;
                OutputInspection inspection = inspect_tool_output(
                    pending.tool, pending.call_id, pending_raw, cfg.max_summary_bytes, max_out);
                inspection.record.rollback_token = pending_rollback_token;
                inspection.record.rollback_available = !pending_rollback_token.empty();
                receipt.outputs.push_back(inspection.record);
                receipt.stats.bytes_received += inspection.record.bytes;
                receipt.stats.redactions += static_cast<uint32_t>(inspection.record.redactions.size());
                for (const auto & reason : inspection.red) push_unique(all_red, reason);
                for (const auto & reason : inspection.nodata) push_unique(all_nodata, reason);

                CachedCall cc;
                cc.call_digest = pending.digest();
                if (inspection.record.quarantined) {
                    receipt.stats.outputs_quarantined++;
                    push_unique(blocked_reasons, inspection.record.quarantine_reason);
                    pending_error = has_prefix(inspection.record.quarantine_reason, "RED:output-too-large")
                                        ? ToolLoopError::OutputTooLarge
                                        : ToolLoopError::InjectionDetected;
                    append_step(ToolLoopState::Quarantine, pending.call_id, pending.tool,
                                inspection.record.quarantine_reason, false,
                                static_cast<uint32_t>(inspection.record.bytes));
                    cache[pending.call_id] = std::move(cc);
                    state = ToolLoopState::Plan;
                } else {
                    receipt.stats.evidence_extracted +=
                        static_cast<uint32_t>(inspection.record.evidence.size());
                    for (const auto & e : inspection.record.evidence) {
                        bool duplicate = false;
                        for (const auto & existing : clean_evidence) {
                            if (existing.citation == e.citation) { duplicate = true; break; }
                        }
                        if (!duplicate) clean_evidence.push_back(e);
                    }
                    push_unique(summaries, inspection.record.summary);
                    cc.evidence = inspection.record.evidence;
                    cache[pending.call_id] = std::move(cc);
                    append_step(ToolLoopState::Quarantine, pending.call_id, pending.tool,
                                "clean", false,
                                static_cast<uint32_t>(inspection.record.bytes));
                    state = ToolLoopState::Plan;
                }
                pending_raw.clear();
                break;
            }

            case ToolLoopState::Verify: {
                if (cfg.producer_plane == cfg.verifier_plane) {
                    pending_error = ToolLoopError::VerifierNotIndependent;
                    state = ToolLoopState::Abstain;
                    break;
                }
                if (clean_evidence.empty()) {
                    pending_error = ToolLoopError::NoEvidence;
                    state = ToolLoopState::Abstain;
                    break;
                }
                VerifierInput input;
                input.task = request.task;
                input.step = static_cast<uint32_t>(receipt.steps.size());
                input.evidence = clean_evidence;
                input.tool_summaries = summaries;
                input.producer_plane = cfg.producer_plane;
                input.verifier_plane = cfg.verifier_plane;

                VerifierVerdict verdict;
                if (request.verifier != nullptr) {
                    try {
                        verdict = request.verifier(input);
                    } catch (const std::exception &) {
                        pending_error = ToolLoopError::PolicyViolation;
                        state = ToolLoopState::Abstain;
                        break;
                    } catch (...) {
                        pending_error = ToolLoopError::PolicyViolation;
                        state = ToolLoopState::Abstain;
                        break;
                    }
                } else {
                    verdict.decision = VerifierDecision::Accept;
                }
                receipt.stats.verifications++;

                if (verdict.decision == VerifierDecision::Accept) {
                    accepted_evidence = clean_evidence;
                    for (auto & e : accepted_evidence) e.verified = true;
                    receipt.stats.evidence_accepted =
                        static_cast<uint32_t>(accepted_evidence.size());
                    append_step(ToolLoopState::Verify, "", "", "accept", false, 0);
                    state = ToolLoopState::Respond;
                } else {
                    last_verifier_reason = bound_reason(verdict.reason);
                    if (receipt.stats.repairs < cfg.max_repair_rounds) {
                        receipt.stats.repairs++;
                        ++repair_round;
                        append_step(ToolLoopState::Verify, "", "",
                                    std::string("rejected:") +
                                        verifier_decision_name(verdict.decision),
                                    false, 0);
                        state = ToolLoopState::Plan;
                    } else {
                        pending_error = ToolLoopError::VerifierRejected;
                        append_step(ToolLoopState::Verify, "", "",
                                    typed_reason(pending_error), false, 0);
                        state = ToolLoopState::Abstain;
                    }
                }
                break;
            }

            case ToolLoopState::Respond: {
                if (accepted_evidence.empty()) {
                    pending_error = ToolLoopError::UngroundedAnswer;
                    state = ToolLoopState::Abstain;
                    break;
                }
                answer = "grounded answer:";
                for (const auto & e : accepted_evidence) {
                    answer += " " + e.key + "=" + e.value + ";";
                }
                answer += " citations:";
                for (const auto & e : accepted_evidence) {
                    answer += " " + e.citation;
                    push_unique(citations, e.citation);
                }
                append_step(ToolLoopState::Respond, "", "", "grounded", false, 0);
                pending_error = ToolLoopError::Ok;
                finished = true;
                break;
            }

            case ToolLoopState::Abstain: {
                if (pending_error == ToolLoopError::Ok) {
                    pending_error = ToolLoopError::NoEvidence;
                }
                const std::string reason = typed_reason(pending_error);
                if (receipt.steps.size() < cfg.max_steps) {
                    append_step(ToolLoopState::Abstain, "", "", reason, false, 0);
                }
                finished = true;
                break;
            }
        }
    }

    if (pending_error == ToolLoopError::Ok && answer.empty()) {
        pending_error = ToolLoopError::StepBudgetExceeded;
    }

    result.error = pending_error;
    result.verdict = error_verdict(pending_error);
    result.reason = typed_reason(pending_error);
    result.answer = answer;
    result.citations = citations;

    for (const auto & reason : blocked_reasons) {
        if (has_prefix(reason, "RED:")) push_unique(all_red, reason);
        else push_unique(all_nodata, reason);
    }
    if (result.verdict == Verdict::NoData) push_unique(all_nodata, result.reason);
    if (result.verdict == Verdict::Red) push_unique(all_red, result.reason);
    result.nodata = all_nodata;
    result.red = all_red;

    receipt.verdict = result.verdict;
    receipt.error = result.error;
    receipt.reason = result.reason;
    receipt.answer = answer;
    receipt.citations = citations;
    receipt.accepted_evidence = accepted_evidence;
    receipt.nodata = all_nodata;
    receipt.red = all_red;
    receipt.stats.ticks_used = tick;
    receipt.trace_sha256 = sha256_impl(canonical_trace(receipt));
    receipt.receipt_sha256 = sha256_impl(canonical_receipt_body(receipt));
    return result;
}

bool verify_receipt(const ToolLoopReceipt & receipt, std::string * why) {
    auto fail = [&](ToolLoopError error) {
        if (why != nullptr) *why = typed_reason(error);
        return false;
    };
    for (const auto & s : receipt.steps) {
        if (s.digest != sha256_impl(canonical_step(s))) return fail(ToolLoopError::InvalidReceipt);
    }
    const std::string trace = sha256_impl(canonical_trace(receipt));
    if (trace != receipt.trace_sha256) return fail(ToolLoopError::InvalidReceipt);
    const std::string body = sha256_impl(canonical_receipt_body(receipt));
    if (body != receipt.receipt_sha256) return fail(ToolLoopError::InvalidReceipt);

    // Semantic consistency: a digest is integrity, not authenticity, so also
    // reject receipts whose fields disagree with the typed state machine.
    if (receipt.verdict != error_verdict(receipt.error)) return fail(ToolLoopError::InvalidReceipt);
    if (receipt.reason != typed_reason(receipt.error)) return fail(ToolLoopError::InvalidReceipt);
    for (const auto & citation : receipt.citations) {
        bool found = false;
        for (const auto & e : receipt.accepted_evidence) {
            if (e.citation == citation) found = true;
        }
        if (!found) return fail(ToolLoopError::InvalidReceipt);
    }
    for (const auto & e : receipt.accepted_evidence) {
        if (!e.verified || e.citation.empty() || e.quote_sha256.empty()) {
            return fail(ToolLoopError::InvalidReceipt);
        }
    }
    for (const auto & o : receipt.outputs) {
        for (const auto & e : o.evidence) {
            if (e.output_sha256 != o.output_sha256) return fail(ToolLoopError::InvalidReceipt);
        }
    }
    if (why != nullptr) *why = "OK";
    return true;
}

} // namespace tool_loop
} // namespace cyber_llama
