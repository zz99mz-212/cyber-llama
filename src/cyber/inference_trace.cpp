// Clean-room deterministic inference trace / span recorder and replay verifier.
// Classical CPU scalar C++17 only; no quantum algorithm or speedup claim.
// See include/cyber_llama/inference_trace.hpp for the contract.

#include "cyber_llama/inference_trace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cyber_llama {
namespace inference_trace {

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "deterministic CPU trace/span recorder and no-re-execution replay; "
           "no quantum algorithm or speedup is claimed";
}

const char * status_name(TraceStatus status) noexcept {
    switch (status) {
    case TraceStatus::Ok: return "OK";
    case TraceStatus::NoData: return "NODATA";
    case TraceStatus::Rejected: return "RED";
    }
    return "UNKNOWN";
}

const char * event_kind_name(EventKind kind) noexcept {
    switch (kind) {
    case EventKind::Request: return "Request";
    case EventKind::SpanBegin: return "SpanBegin";
    case EventKind::HopStart: return "HopStart";
    case EventKind::HopEnd: return "HopEnd";
    case EventKind::LogitsMetrics: return "LogitsMetrics";
    case EventKind::ToolEvidence: return "ToolEvidence";
    case EventKind::SteeringDecision: return "SteeringDecision";
    case EventKind::HaltDecision: return "HaltDecision";
    case EventKind::SchedulerDecision: return "SchedulerDecision";
    case EventKind::VerifierJudge: return "VerifierJudge";
    case EventKind::Final: return "Final";
    case EventKind::SpanEnd: return "SpanEnd";
    }
    return "Unknown";
}

const char * event_kind_token(EventKind kind) noexcept {
    switch (kind) {
    case EventKind::Request: return "request";
    case EventKind::SpanBegin: return "span_begin";
    case EventKind::HopStart: return "hop_start";
    case EventKind::HopEnd: return "hop_end";
    case EventKind::LogitsMetrics: return "logits_metrics";
    case EventKind::ToolEvidence: return "tool_evidence";
    case EventKind::SteeringDecision: return "steering_decision";
    case EventKind::HaltDecision: return "halt_decision";
    case EventKind::SchedulerDecision: return "scheduler_decision";
    case EventKind::VerifierJudge: return "verifier_judge";
    case EventKind::Final: return "final";
    case EventKind::SpanEnd: return "span_end";
    }
    return "unknown";
}

namespace {

inline bool finite(double v) noexcept { return std::isfinite(v); }

TraceResult ok_result() { return TraceResult{TraceStatus::Ok, "OBSERVED"}; }
TraceResult nodata(const char * reason) { return TraceResult{TraceStatus::NoData, reason}; }
TraceResult reject(const char * reason) { return TraceResult{TraceStatus::Rejected, reason}; }

std::string hex_of(const uint8_t * bytes, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0; i < len; ++i) {
        out[2u * i] = kHex[(bytes[i] >> 4) & 0x0fu];
        out[2u * i + 1u] = kHex[bytes[i] & 0x0fu];
    }
    return out;
}

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex ---------------------

class Sha256 {
public:
    Sha256() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
    }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0) return;
        total_bytes_ += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min(len, 64u - buffer_len_);
            std::memcpy(buffer_ + buffer_len_, data, take);
            buffer_len_ += take;
            data += take;
            len -= take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0;
            }
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            while (buffer_len_ < 64u) buffer_[buffer_len_++] = 0u;
            transform(buffer_);
            buffer_len_ = 0;
        }
        while (buffer_len_ < 56u) buffer_[buffer_len_++] = 0u;
        for (size_t i = 0; i < 8u; ++i) {
            buffer_[56u + i] = static_cast<uint8_t>((bit_len >> (56u - 8u * i)) & 0xffu);
        }
        transform(buffer_);
        for (size_t i = 0; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[4u * i + 1u] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[4u * i + 2u] = static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
            out[4u * i + 3u] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static const uint32_t k[64] = {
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
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (size_t i = 16; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7) ^ rotr(w[i - 15u], 18) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = rotr(w[i - 2u], 17) ^ rotr(w[i - 2u], 19) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint32_t state_[8];
    uint8_t buffer_[64];
    size_t buffer_len_ = 0;
    uint64_t total_bytes_ = 0;
};

std::string sha256_of(const void * data, size_t len) {
    Sha256 ctx;
    if (data != nullptr && len > 0) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    ctx.final(digest);
    return hex_of(digest, sizeof(digest));
}

// ---- canonical JSON --------------------------------------------------------

std::string format_double(double v) {
    if (v == 0.0) v = 0.0; // normalize -0.0 so the canonical form is stable
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

void append_json_string(std::string & out, const std::string & s) {
    out.push_back('"');
    for (const unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (c < 0x20u) {
                char esc[7];
                std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
                out += esc;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
}

void append_metrics(std::string & out, const Metrics & m) {
    if (!m.present) {
        out += ",\"m\":false";
        return;
    }
    out += ",\"m\":true";
    out += ",\"entropy\":";
    out += format_double(m.entropy);
    out += ",\"top1_logit\":";
    out += format_double(m.top1_logit);
    out += ",\"top1_prob\":";
    out += format_double(m.top1_prob);
    out += ",\"margin\":";
    out += format_double(m.margin);
    out += ",\"token\":";
    out += std::to_string(m.token);
}

// ---- minimal strict JSON field reader --------------------------------------
//
// Keys are unique and canonical field order is fixed, and string values escape
// their quotes, so the exact token `"key":` cannot appear inside a value. A
// key-scoped scan is therefore unambiguous for the canonical format we emit.

size_t find_key(const std::string & line, const char * key) {
    const std::string token = std::string("\"") + key + "\":";
    const size_t pos = line.find(token);
    if (pos == std::string::npos) return std::string::npos;
    return pos + token.size();
}

bool parse_u64_at(const std::string & s, size_t pos, uint64_t * out) {
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
    const char * begin = s.c_str() + pos;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(begin, &end, 10);
    if (end == begin) return false;
    if (*end != ',' && *end != '}') return false;
    *out = static_cast<uint64_t>(v);
    return true;
}

bool parse_double_at(const std::string & s, size_t pos, double * out) {
    if (pos >= s.size()) return false;
    const char * begin = s.c_str() + pos;
    char * end = nullptr;
    const double v = std::strtod(begin, &end);
    if (end == begin) return false;
    if (*end != ',' && *end != '}') return false;
    if (!std::isfinite(v)) return false;
    *out = v;
    return true;
}

bool parse_bool_at(const std::string & s, size_t pos, bool * out) {
    if (s.compare(pos, 4, "true") == 0) {
        const size_t after = pos + 4;
        if (after < s.size() && s[after] != ',' && s[after] != '}') return false;
        *out = true;
        return true;
    }
    if (s.compare(pos, 5, "false") == 0) {
        const size_t after = pos + 5;
        if (after < s.size() && s[after] != ',' && s[after] != '}') return false;
        *out = false;
        return true;
    }
    return false;
}

bool parse_string_at(const std::string & s, size_t pos, std::string * out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    std::string value;
    size_t i = pos + 1;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i++]);
        if (c == '"') {
            *out = std::move(value);
            return true;
        }
        if (c != '\\') {
            value.push_back(static_cast<char>(c));
            continue;
        }
        if (i >= s.size()) return false;
        const char esc = s[i++];
        switch (esc) {
        case '"': value.push_back('"'); break;
        case '\\': value.push_back('\\'); break;
        case '/': value.push_back('/'); break;
        case 'n': value.push_back('\n'); break;
        case 'r': value.push_back('\r'); break;
        case 't': value.push_back('\t'); break;
        case 'b': value.push_back('\b'); break;
        case 'f': value.push_back('\f'); break;
        case 'u': {
            if (i + 4 > s.size()) return false;
            unsigned code = 0;
            for (int k = 0; k < 4; ++k) {
                const char h = s[i++];
                code <<= 4;
                if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                else return false;
            }
            if (code < 0x80u) {
                value.push_back(static_cast<char>(code));
            } else if (code < 0x800u) {
                value.push_back(static_cast<char>(0xc0u | (code >> 6)));
                value.push_back(static_cast<char>(0x80u | (code & 0x3fu)));
            } else {
                value.push_back(static_cast<char>(0xe0u | (code >> 12)));
                value.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3fu)));
                value.push_back(static_cast<char>(0x80u | (code & 0x3fu)));
            }
            break;
        }
        default:
            return false;
        }
    }
    return false;
}

bool field_u64(const std::string & line, const char * key, uint64_t * out) {
    const size_t pos = find_key(line, key);
    return pos != std::string::npos && parse_u64_at(line, pos, out);
}

bool field_double(const std::string & line, const char * key, double * out) {
    const size_t pos = find_key(line, key);
    return pos != std::string::npos && parse_double_at(line, pos, out);
}

bool field_bool(const std::string & line, const char * key, bool * out) {
    const size_t pos = find_key(line, key);
    return pos != std::string::npos && parse_bool_at(line, pos, out);
}

bool field_string(const std::string & line, const char * key, std::string * out) {
    const size_t pos = find_key(line, key);
    return pos != std::string::npos && parse_string_at(line, pos, out);
}

bool parse_event_line(const std::string & line, TraceEvent * event) {
    if (line.size() < 2 || line.front() != '{' || line.back() != '}') return false;

    uint64_t version = 0, seq = 0, clock = 0, trace = 0, span = 0, parent = 0;
    uint64_t kind = 0, hop = 0;
    if (!field_u64(line, "v", &version)) return false;
    if (!field_u64(line, "seq", &seq)) return false;
    if (!field_u64(line, "clock", &clock)) return false;
    if (!field_u64(line, "trace", &trace)) return false;
    if (!field_u64(line, "span", &span)) return false;
    if (!field_u64(line, "parent", &parent)) return false;
    if (!field_u64(line, "kind", &kind)) return false;
    if (!field_u64(line, "hop", &hop)) return false;
    if (version > std::numeric_limits<uint32_t>::max()) return false;
    if (hop > std::numeric_limits<uint32_t>::max()) return false;
    if (kind > static_cast<uint64_t>(EventKind::SpanEnd)) return false;

    TraceEvent parsed;
    parsed.version = static_cast<uint32_t>(version);
    parsed.seq = seq;
    parsed.clock = clock;
    parsed.trace = trace;
    parsed.span = span;
    parsed.parent = parent;
    parsed.kind = static_cast<EventKind>(kind);
    parsed.hop = static_cast<uint32_t>(hop);

    if (!field_string(line, "label", &parsed.label)) return false;
    if (!field_string(line, "payload", &parsed.payload)) return false;

    bool metrics_present = false;
    if (!field_bool(line, "m", &metrics_present)) return false;
    if (metrics_present) {
        parsed.metrics.present = true;
        uint64_t token = 0;
        if (!field_double(line, "entropy", &parsed.metrics.entropy)) return false;
        if (!field_double(line, "top1_logit", &parsed.metrics.top1_logit)) return false;
        if (!field_double(line, "top1_prob", &parsed.metrics.top1_prob)) return false;
        if (!field_double(line, "margin", &parsed.metrics.margin)) return false;
        if (!field_u64(line, "token", &token)) return false;
        if (token > std::numeric_limits<uint32_t>::max()) return false;
        parsed.metrics.token = static_cast<uint32_t>(token);
    }

    if (!field_string(line, "prev", &parsed.prev_sha256)) return false;
    if (!field_string(line, "sha", &parsed.event_sha256)) return false;

    *event = std::move(parsed);
    return true;
}

RecorderConfig normalize_config(RecorderConfig config) {
    if (config.ring_capacity == 0) config.ring_capacity = 1;
    if (config.ring_capacity > kHardMaxRingCapacity) config.ring_capacity = kHardMaxRingCapacity;
    if (config.spill_capacity > kHardMaxSpillCapacity) config.spill_capacity = kHardMaxSpillCapacity;
    if (config.max_payload_bytes == 0) config.max_payload_bytes = 1;
    if (config.max_payload_bytes > kHardMaxPayloadBytes) config.max_payload_bytes = kHardMaxPayloadBytes;
    if (config.max_events == 0) config.max_events = 1;
    if (config.clock_step == 0) config.clock_step = 1;
    return config;
}

bool is_descendant(const std::unordered_map<SpanId, SpanId> & parent_of, SpanId span,
                   SpanId ancestor) {
    // Walk up the parent chain with a bounded step count (cycle-proof).
    size_t steps = 0;
    const size_t bound = parent_of.size() + 1u;
    SpanId cur = span;
    while (cur != 0 && steps++ < bound) {
        const auto it = parent_of.find(cur);
        if (it == parent_of.end()) return false;
        cur = it->second;
        if (cur == ancestor) return true;
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// Digest helpers
// ---------------------------------------------------------------------------

std::string sha256_hex(const std::string & bytes) {
    return sha256_of(bytes.data(), bytes.size());
}

std::string canonical_event_body(const TraceEvent & e) {
    std::string out;
    out.reserve(320);
    out += "{\"v\":";
    out += std::to_string(e.version);
    out += ",\"seq\":";
    out += std::to_string(e.seq);
    out += ",\"clock\":";
    out += std::to_string(e.clock);
    out += ",\"trace\":";
    out += std::to_string(e.trace);
    out += ",\"span\":";
    out += std::to_string(e.span);
    out += ",\"parent\":";
    out += std::to_string(e.parent);
    out += ",\"kind\":";
    out += std::to_string(static_cast<int32_t>(e.kind));
    out += ",\"hop\":";
    out += std::to_string(e.hop);
    out += ",\"label\":";
    append_json_string(out, e.label);
    out += ",\"payload\":";
    append_json_string(out, e.payload);
    append_metrics(out, e.metrics);
    out += ",\"prev\":";
    append_json_string(out, e.prev_sha256);
    out += "}";
    return out;
}

std::string event_sha256(const TraceEvent & e) {
    const std::string body = canonical_event_body(e);
    return sha256_of(body.data(), body.size());
}

std::string canonical_event_json(const TraceEvent & e) {
    const std::string body = canonical_event_body(e);
    // body always ends with '}'
    std::string out = body.substr(0, body.size() - 1u);
    out += ",\"sha\":";
    append_json_string(out, e.event_sha256);
    out += "}";
    return out;
}

bool verify_event_sha256(const TraceEvent & e) {
    return e.event_sha256.size() == 64u && event_sha256(e) == e.event_sha256;
}

std::string canonical_seal_body(const TraceSeal & s) {
    std::string out;
    out += "{\"v\":";
    out += std::to_string(s.version);
    out += ",\"events\":";
    out += std::to_string(s.events);
    out += ",\"spans\":";
    out += std::to_string(s.spans);
    out += ",\"open\":";
    out += std::to_string(s.open_spans);
    out += ",\"head\":";
    append_json_string(out, s.head_sha256);
    out += "}";
    return out;
}

std::string seal_sha256(const TraceSeal & s) {
    const std::string body = canonical_seal_body(s);
    return sha256_of(body.data(), body.size());
}

bool verify_seal(const TraceSeal & s) {
    return s.version == kFormatVersion && s.head_sha256.size() == 64u &&
           s.seal_sha256.size() == 64u && seal_sha256(s) == s.seal_sha256;
}

std::string redact_secret(const std::string & secret) {
    const std::string digest = sha256_hex(secret);
    return "[REDACTED:len=" + std::to_string(secret.size()) + ":sha256=" +
           digest.substr(0, 16) + "]";
}

// ---------------------------------------------------------------------------
// Recorder
// ---------------------------------------------------------------------------

Recorder::Recorder(TraceId trace_id, RecorderConfig config)
    : trace_id_(trace_id), config_(normalize_config(config)) {
    head_sha256_ = std::string(64, '0');
}

void Recorder::reset() {
    ring_.clear();
    ring_head_ = 0;
    spill_.clear();
    open_.clear();
    total_recorded_ = 0;
    dropped_ = 0;
    next_seq_ = 0;
    clock_ = 0;
    next_span_ = 0;
    closed_spans_ = 0;
    spill_overflow_ = false;
    head_sha256_ = std::string(64, '0');
}

const Recorder::OpenSpan * Recorder::find_open(SpanId span) const {
    for (auto it = open_.rbegin(); it != open_.rend(); ++it) {
        if (it->span == span) return &*it;
    }
    return nullptr;
}

SpanOpenResult Recorder::open_span(SpanId parent, const std::string & label) {
    if (!config_.enabled) {
        return SpanOpenResult{ok_result(), ++next_span_};
    }
    const SpanId top = open_.empty() ? kNoSpan : open_.back().span;
    if (parent != top) {
        return SpanOpenResult{reject("RED:span-order"), 0};
    }
    if (next_span_ == std::numeric_limits<SpanId>::max()) {
        return SpanOpenResult{nodata("NODATA:span-limit"), 0};
    }
    const SpanId span = next_span_ + 1u;
    TraceResult result =
        append_event(EventKind::SpanBegin, span, parent, 0, label, std::string(), Metrics());
    if (!result.ok()) return SpanOpenResult{result, 0};
    next_span_ = span;
    OpenSpan frame;
    frame.span = span;
    frame.parent = parent;
    frame.begin_clock = clock_;
    open_.push_back(frame);
    return SpanOpenResult{ok_result(), span};
}

TraceResult Recorder::close_span(SpanId span) {
    if (!config_.enabled) return ok_result();
    if (open_.empty() || open_.back().span != span) {
        return reject("RED:span-order");
    }
    const SpanId parent = open_.back().parent;
    TraceResult result =
        append_event(EventKind::SpanEnd, span, parent, 0, std::string(), std::string(), Metrics());
    if (!result.ok()) return result;
    open_.pop_back();
    ++closed_spans_;
    return ok_result();
}

TraceResult Recorder::record(EventKind kind, SpanId span, const std::string & label) {
    return record_at(kind, span, 0, label, std::string(), Metrics());
}

TraceResult Recorder::record(EventKind kind, SpanId span, const std::string & label,
                             const Metrics & metrics) {
    return record_at(kind, span, 0, label, std::string(), metrics);
}

TraceResult Recorder::record(EventKind kind, SpanId span, const std::string & label,
                             const std::string & payload, const Metrics & metrics) {
    return record_at(kind, span, 0, label, payload, metrics);
}

TraceResult Recorder::record_at(EventKind kind, SpanId span, uint32_t hop,
                                const std::string & label, const std::string & payload,
                                const Metrics & metrics) {
    if (!config_.enabled) return ok_result();
    if (kind == EventKind::SpanBegin || kind == EventKind::SpanEnd) {
        return reject("RED:reserved-kind");
    }
    const OpenSpan * frame = find_open(span);
    if (frame == nullptr) return reject("RED:span-not-open");
    return append_event(kind, span, frame->parent, hop, label, payload, metrics);
}

TraceResult Recorder::request(SpanId span, const std::string & label,
                              const std::string & payload) {
    return record_at(EventKind::Request, span, 0, label, payload, Metrics());
}

TraceResult Recorder::hop_start(SpanId span, uint32_t hop, const Metrics & metrics) {
    return record_at(EventKind::HopStart, span, hop, std::string(), std::string(), metrics);
}

TraceResult Recorder::hop_end(SpanId span, uint32_t hop, const Metrics & metrics) {
    return record_at(EventKind::HopEnd, span, hop, std::string(), std::string(), metrics);
}

TraceResult Recorder::logits_metrics(SpanId span, uint32_t hop, const Metrics & metrics) {
    return record_at(EventKind::LogitsMetrics, span, hop, std::string(), std::string(), metrics);
}

TraceResult Recorder::tool_evidence(SpanId span, const std::string & label,
                                    const std::string & payload) {
    return record_at(EventKind::ToolEvidence, span, 0, label, payload, Metrics());
}

TraceResult Recorder::steering_decision(SpanId span, const std::string & label,
                                        const std::string & payload) {
    return record_at(EventKind::SteeringDecision, span, 0, label, payload, Metrics());
}

TraceResult Recorder::halt_decision(SpanId span, const std::string & label,
                                    const std::string & payload) {
    return record_at(EventKind::HaltDecision, span, 0, label, payload, Metrics());
}

TraceResult Recorder::scheduler_decision(SpanId span, const std::string & label,
                                         const std::string & payload) {
    return record_at(EventKind::SchedulerDecision, span, 0, label, payload, Metrics());
}

TraceResult Recorder::verifier_judge(SpanId span, const std::string & label,
                                     const std::string & payload) {
    return record_at(EventKind::VerifierJudge, span, 0, label, payload, Metrics());
}

TraceResult Recorder::final(SpanId span, const std::string & label,
                            const std::string & payload) {
    return record_at(EventKind::Final, span, 0, label, payload, Metrics());
}

TraceResult Recorder::append_event(EventKind kind, SpanId span, SpanId parent, uint32_t hop,
                                   const std::string & label, const std::string & payload_in,
                                   const Metrics & metrics) {
    if (hop > kMaxHop) return reject("RED:invalid-hop");
    if (metrics.present) {
        if (!finite(metrics.entropy) || !finite(metrics.top1_logit) ||
            !finite(metrics.top1_prob) || !finite(metrics.margin)) {
            return nodata("NODATA:non-finite-metric");
        }
        if (metrics.entropy < 0.0 || metrics.margin < 0.0 ||
            metrics.top1_prob < 0.0 || metrics.top1_prob > 1.0) {
            return nodata("NODATA:metric-out-of-range");
        }
    }
    if (label.size() > config_.max_payload_bytes) return reject("RED:oversize");

    std::string payload = payload_in;
    if (config_.redact_payloads && !payload.empty()) {
        payload = redact_secret(payload);
    }
    if (payload.size() > config_.max_payload_bytes) return reject("RED:oversize");
    if (total_recorded_ >= config_.max_events) return nodata("NODATA:event-limit");

    TraceEvent event;
    event.version = kFormatVersion;
    event.seq = next_seq_;
    clock_ += config_.clock_step;
    event.clock = clock_;
    event.trace = trace_id_;
    event.span = span;
    event.parent = parent;
    event.kind = kind;
    event.hop = hop;
    event.label = label;
    event.payload = std::move(payload);
    event.metrics = metrics;
    event.prev_sha256 = head_sha256_;
    event.event_sha256 = event_sha256(event);

    head_sha256_ = event.event_sha256;
    ++next_seq_;
    ++total_recorded_;
    push_event(std::move(event));
    return ok_result();
}

void Recorder::push_event(TraceEvent event) {
    if (ring_.size() < config_.ring_capacity) {
        ring_.push_back(std::move(event));
        return;
    }
    // Ring is full: evict the oldest event into the bounded spill segment.
    TraceEvent oldest = std::move(ring_[ring_head_]);
    if (spill_.size() < config_.spill_capacity) {
        spill_.push_back(std::move(oldest));
    } else {
        ++dropped_;
        spill_overflow_ = true;
    }
    ring_[ring_head_] = std::move(event);
    ring_head_ = (ring_head_ + 1u) % ring_.size();
}

std::vector<TraceEvent> Recorder::snapshot() const {
    std::vector<TraceEvent> out;
    out.reserve(spill_.size() + ring_.size());
    for (const auto & event : spill_) out.push_back(event);
    for (size_t i = 0; i < ring_.size(); ++i) {
        out.push_back(ring_[(ring_head_ + i) % ring_.size()]);
    }
    return out;
}

std::vector<TraceEvent> Recorder::query(const SpanQuery & filter) const {
    const std::vector<TraceEvent> all = snapshot();
    std::unordered_map<SpanId, SpanId> parent_of;
    if (filter.match_span && filter.include_descendants) {
        for (const auto & event : all) parent_of.emplace(event.span, event.parent);
    }
    std::vector<TraceEvent> out;
    for (const auto & event : all) {
        if (filter.match_trace && event.trace != filter.trace) continue;
        if (filter.match_kind && event.kind != filter.kind) continue;
        if (filter.match_span) {
            bool match = event.span == filter.span;
            if (!match && filter.include_descendants) {
                match = is_descendant(parent_of, event.span, filter.span);
            }
            if (!match) continue;
        }
        if (filter.min_clock_set && event.clock < filter.min_clock) continue;
        if (filter.max_clock_set && event.clock > filter.max_clock) continue;
        out.push_back(event);
        if (filter.limit != 0 && out.size() >= filter.limit) break;
    }
    return out;
}

std::string Recorder::export_jsonl() const {
    std::string out;
    for (const auto & event : snapshot()) {
        out += canonical_event_json(event);
        out.push_back('\n');
    }
    return out;
}

TraceSeal Recorder::seal() const {
    TraceSeal s;
    s.version = kFormatVersion;
    s.events = total_recorded_;
    s.spans = closed_spans_;
    s.open_spans = open_.size();
    s.head_sha256 = head_sha256_;
    s.seal_sha256 = seal_sha256(s);
    return s;
}

ExportResult Recorder::export_trace() const {
    ExportResult result;
    result.jsonl = export_jsonl();
    result.seal = seal();
    result.dropped = dropped_;
    result.result = (spill_overflow_ || dropped_ > 0) ? nodata("NODATA:spill-overflow")
                                                    : ok_result();
    return result;
}

// ---------------------------------------------------------------------------
// Parse + replay
// ---------------------------------------------------------------------------

ParsedTrace parse_jsonl(const std::string & jsonl) {
    ParsedTrace out;
    size_t start = 0;
    size_t index = 0;
    while (start < jsonl.size()) {
        const size_t newline = jsonl.find('\n', start);
        const std::string line =
            (newline == std::string::npos) ? jsonl.substr(start)
                                          : jsonl.substr(start, newline - start);
        start = (newline == std::string::npos) ? jsonl.size() : newline + 1;
        if (line.empty()) {
            if (start >= jsonl.size()) break; // trailing newline
            out.status = TraceStatus::Rejected;
            out.reason = "RED:malformed-line";
            out.error_line = index;
            out.events.clear();
            return out;
        }
        TraceEvent event;
        if (!parse_event_line(line, &event)) {
            out.status = TraceStatus::Rejected;
            out.reason = "RED:malformed-line";
            out.error_line = index;
            out.events.clear();
            return out;
        }
        out.events.push_back(std::move(event));
        ++index;
    }
    return out;
}

ReplayReport replay_verify(const std::string & jsonl, const TraceSeal * expected_seal) {
    ReplayReport report;
    const ParsedTrace parsed = parse_jsonl(jsonl);
    if (parsed.status != TraceStatus::Ok) {
        report.status = parsed.status;
        report.reason = parsed.reason;
        report.error_line = parsed.error_line;
        return report;
    }
    const auto & events = parsed.events;

    if (expected_seal != nullptr) {
        report.seal_checked = true;
        if (!verify_seal(*expected_seal)) {
            report.status = TraceStatus::Rejected;
            report.reason = "RED:seal-tamper";
            return report;
        }
    }

    const std::string genesis(64, '0');
    if (events.empty()) {
        report.head_sha256 = genesis;
        if (expected_seal == nullptr) {
            report.status = TraceStatus::NoData;
            report.reason = "NODATA:empty-trace";
            return report;
        }
        report.seal_matches = expected_seal->events == 0 && expected_seal->spans == 0 &&
                              expected_seal->open_spans == 0 &&
                              expected_seal->head_sha256 == genesis;
        if (!report.seal_matches) {
            report.status = TraceStatus::Rejected;
            report.reason = "RED:truncated";
            return report;
        }
        return report;
    }

    std::vector<SpanId> stack;
    std::unordered_map<SpanId, SpanId> open_parent;
    std::unordered_set<SpanId> seen_spans;
    const TraceId trace_id = events.front().trace;
    SpanId last_span = 0;
    std::string prev = genesis;
    uint64_t last_clock = 0;
    uint64_t spans_opened = 0;

    for (size_t i = 0; i < events.size(); ++i) {
        const TraceEvent & event = events[i];
        const auto fail = [&](const char * reason) {
            report.status = TraceStatus::Rejected;
            report.reason = reason;
            report.error_line = i;
            report.head_sha256 = prev;
            return report;
        };

        if (event.version != kFormatVersion) return fail("RED:unsupported-version");
        if (event.seq != static_cast<uint64_t>(i)) return fail("RED:out-of-order");
        if (i > 0 && event.clock <= last_clock) return fail("RED:out-of-order");
        last_clock = event.clock;
        if (event.prev_sha256 != prev) return fail("RED:chain-tamper");
        if (!verify_event_sha256(event)) return fail("RED:chain-tamper");
        prev = event.event_sha256;
        if (event.hop > kMaxHop) return fail("RED:invalid-hop");
        if (event.trace != trace_id) return fail("RED:invalid-trace");
        if (event.metrics.present &&
            (event.metrics.entropy < 0.0 || event.metrics.margin < 0.0 ||
             event.metrics.top1_prob < 0.0 || event.metrics.top1_prob > 1.0)) {
            return fail("RED:invalid-metric");
        }

        if (event.kind == EventKind::SpanBegin) {
            const SpanId top = stack.empty() ? kNoSpan : stack.back();
            if (event.parent != top) return fail("RED:span-order");
            if (event.span == 0 || event.span <= last_span ||
                !seen_spans.insert(event.span).second) {
                return fail("RED:span-order");
            }
            last_span = event.span;
            stack.push_back(event.span);
            open_parent.emplace(event.span, event.parent);
            ++spans_opened;
        } else if (event.kind == EventKind::SpanEnd) {
            if (stack.empty() || stack.back() != event.span) return fail("RED:span-order");
            const auto it = open_parent.find(event.span);
            if (it == open_parent.end() || it->second != event.parent) {
                return fail("RED:invalid-parent");
            }
            open_parent.erase(it);
            stack.pop_back();
        } else {
            const auto it = open_parent.find(event.span);
            if (it == open_parent.end()) return fail("RED:span-not-open");
            if (it->second != event.parent) return fail("RED:invalid-parent");
        }
        ++report.events_verified;
    }

    report.head_sha256 = prev;
    report.last_seq = events.back().seq;
    report.spans = spans_opened;

    if (!stack.empty()) {
        report.status = TraceStatus::Rejected;
        report.reason = "RED:span-unclosed";
        return report;
    }

    if (expected_seal != nullptr) {
        report.seal_matches = expected_seal->events == events.size() &&
                              expected_seal->spans == spans_opened &&
                              expected_seal->open_spans == 0 &&
                              expected_seal->head_sha256 == prev;
        if (!report.seal_matches) {
            report.status = TraceStatus::Rejected;
            report.reason = expected_seal->events > events.size() ? "RED:truncated"
                                                                 : "RED:seal-mismatch";
            return report;
        }
    }

    report.status = TraceStatus::Ok;
    report.reason = "OBSERVED";
    return report;
}

} // namespace inference_trace
} // namespace cyber_llama
